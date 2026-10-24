// libnpu kernels in the operator sequences torch_npu issues, on deterministic inputs (bitexact.py's det()),
// with an FNV-1a digest of each output and of every output row: build for host emulation (functional model) and
// bare metal (RTL simulation / FPGA, real Xnpu instructions) and compare.  Reproduces, outside Linux and PyTorch,
// kernels whose results differed between the RTL NPU and the functional model on the FPGA.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "npu_kernels.h"
#include "npu_host.h"
#include "npu_runtime.h"

#ifdef NPU_BAREMETAL
#include <cerrno>
#include <cstdlib>
extern "C" {
void *__dso_handle = &__dso_handle;
// as sw/npu_llm/bm/bm_main.cc: the raw pointer sits just below the aligned block (npurt::free64 frees it)
int posix_memalign(void **p, size_t align, size_t size) {
  void *raw = malloc(size + align + sizeof(void *));
  if (!raw) return ENOMEM;
  uintptr_t a = ((uintptr_t)raw + sizeof(void *) + align - 1) & ~(uintptr_t)(align - 1);
  ((void **)a)[-1] = raw;
  *p = (void *)a;
  return 0;
}
}
#endif

using npuk::TV;
using npurt::Cmd;

static float det(int64_t i, int seed, float scale = 1.f) {
  int64_t v = ((i * 2654435761LL + seed * 40503LL) % 1021) - 510;
  return (float)v / 768.0f * scale;
}
static uint16_t f2bf(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
static uint16_t f2h(float f) {  // fp16, round to nearest even (normal range only)
  uint32_t u; memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000; int e = (int)((u >> 23) & 0xff) - 127 + 15; uint32_t m = u & 0x7fffff;
  if (e <= 0) return (uint16_t)s;
  uint32_t r = m >> 13, rem = m & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
  if (r == 0x400) { r = 0; e++; }
  return (uint16_t)(s | (e << 10) | r);
}
static uint64_t fnv(const void *p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ULL;
  return h;
}
// digests under host emulation (functional model), for runs without a host to compare against
static const struct { const char *name; uint64_t h; } kExpect[] = {
    {"abs_plus_one_f32", 0x28d17e50e402cc31ULL},    {"abs_plus_one_bf16", 0x30200dec60896593ULL},
    {"linear_cpubias_bf16", 0x765f6776b71c9277ULL}, {"linear_bias_bf16", 0x765f6776b71c9277ULL},
    {"w4a8_m5", 0x65eb411fe3147562ULL},             {"w4a8_m8", 0xf1456806875ef028ULL}};
static int g_fail = 0;
static void report(const char *name, const void *p, int64_t rows, int64_t row_bytes) {
  uint64_t h = fnv(p, (size_t)(rows * row_bytes));
  const char *v = "";
  for (auto &e : kExpect)
    if (!strcmp(e.name, name)) { v = e.h == h ? "MATCH" : "DIFF"; g_fail += e.h != h; }
  printf("%-22s %016llx %-5s rows:", name, (unsigned long long)h, v);
  for (int64_t r = 0; r < rows; r++) printf(" %04x", (unsigned)(fnv((const uint8_t *)p + r * row_bytes, (size_t)row_bytes) & 0xffff));
  printf("\n");
}
template <class T> static T *alloc(int64_t n) { return (T *)npurt::alloc64((size_t)n * sizeof(T)); }

// y = abs(x) (one command), z = y + 1 (scalar operand: a stride-0 konst stream), as torch_npu's x.abs() + 1
static void abs_plus_one(int dt) {
  const int64_t n = 4 * 7 * 128, es = dt == NPU_DT_F32 ? 4 : 2;
  void *x = npurt::alloc64(n * es), *y = npurt::alloc64(n * es), *z = npurt::alloc64(n * es);
  for (int64_t i = 0; i < n; i++) {
    float v = det(i, 3);
    if (dt == NPU_DT_F32) ((float *)x)[i] = v; else ((uint16_t *)x)[i] = f2bf(v);
  }
  TV tx = npuk::tv_contig(x, dt, {4, 7, 128}), ty = npuk::tv_contig(y, dt, {4, 7, 128}), tz = npuk::tv_contig(z, dt, {4, 7, 128});
  { Cmd c; npuk::elementwise(c, NPU_V_ABS, ty, &tx); c.submit(); }
  { Cmd c; TV one = npuk::tv_scalar(c.konst(1.f), NPU_DT_F32, tz);
    npuk::elementwise(c, NPU_V_ADD, tz, &ty, &one, nullptr, 1.f); c.submit(); }
  report(dt == NPU_DT_F32 ? "abs_plus_one_f32" : "abs_plus_one_bf16", z, 28, 128 * es);
}

// F.linear(x, w, b) in bf16: bias converted to an fp32 scratch vector by a VXU AXPBY, then a GEMM that reads it
// in its epilogue, in one command (torch_npu gemm_with_bias)
static void linear_bias_bf16() {
  const int64_t M = 28, K = 128, N = 48;
  uint16_t *x = alloc<uint16_t>(M * K), *w = alloc<uint16_t>(N * K), *b = alloc<uint16_t>(N), *o = alloc<uint16_t>(M * N);
  for (int64_t i = 0; i < M * K; i++) x[i] = f2bf(det(i, 3));
  for (int64_t i = 0; i < N * K; i++) w[i] = f2bf(det(i, 5));
  for (int64_t i = 0; i < N; i++) b[i] = f2bf(det(i, 6));
  Cmd c;
  float *bb = (float *)c.scratch(N * 4);
  TV bt = npuk::tv_contig(bb, NPU_DT_F32, {N}), bs = npuk::tv_contig(b, NPU_DT_BF16, {N});
  npuk::elementwise(c, NPU_V_AXPBY, bt, &bs, nullptr, nullptr, 1.f, 0.f);
  int64_t asz[3] = {1, M, K}, ast[3] = {M * K, K, 1}, bsz[3] = {1, K, N}, bst[3] = {N * K, 1, K}, osz[3] = {1, M, N},
          ost[3] = {M * N, N, 1};
  TV a3 = npuk::tv(x, NPU_DT_BF16, 3, asz, ast), b3 = npuk::tv(w, NPU_DT_BF16, 3, bsz, bst), o3 = npuk::tv(o, NPU_DT_BF16, 3, osz, ost);
  npuk::matmul(c, o3, a3, b3, bb, 1.f, 0.f, false);
  c.submit();
  report("linear_bias_bf16", o, M, N * 2);
}

// the same GEMM with the bias vector written by the CPU (no VXU producer in the command)
static void linear_cpubias_bf16() {
  const int64_t M = 28, K = 128, N = 48;
  uint16_t *x = alloc<uint16_t>(M * K), *w = alloc<uint16_t>(N * K), *o = alloc<uint16_t>(M * N);
  float *bb = alloc<float>(N);
  for (int64_t i = 0; i < M * K; i++) x[i] = f2bf(det(i, 3));
  for (int64_t i = 0; i < N * K; i++) w[i] = f2bf(det(i, 5));
  for (int64_t i = 0; i < N; i++) { uint32_t u = (uint32_t)f2bf(det(i, 6)) << 16; memcpy(&bb[i], &u, 4); }
  Cmd c;
  int64_t asz[3] = {1, M, K}, ast[3] = {M * K, K, 1}, bsz[3] = {1, K, N}, bst[3] = {N * K, 1, K}, osz[3] = {1, M, N},
          ost[3] = {M * N, N, 1};
  TV a3 = npuk::tv(x, NPU_DT_BF16, 3, asz, ast), b3 = npuk::tv(w, NPU_DT_BF16, 3, bsz, bst), o3 = npuk::tv(o, NPU_DT_BF16, 3, osz, ost);
  npuk::matmul(c, o3, a3, b3, bb, 1.f, 0.f, false);
  c.submit();
  report("linear_cpubias_bf16", o, M, N * 2);
}

// W4A8 linear, M = 5: activations quantised by the VXU (QUANT_Q8) into scratch, then the INT GEMM (one command)
static void w4a8(int64_t M) {
  const int64_t K = 256, N = 96;
  uint16_t *x = alloc<uint16_t>(M * K), *sw = alloc<uint16_t>(N * K / 32), *o = alloc<uint16_t>(M * N);
  uint8_t *qw = alloc<uint8_t>(N * K / 2);
  for (int64_t i = 0; i < M * K; i++) x[i] = f2bf(det(i, 11));
  for (int64_t i = 0; i < N * K / 2; i++) qw[i] = (uint8_t)(((i * 2654435761LL) >> 7) & 0xff);
  for (int64_t i = 0; i < N * K / 32; i++) sw[i] = f2h(0.01f + 0.001f * (float)(i % 17));
  Cmd c;
  TV to = npuk::tv_contig(o, NPU_DT_BF16, {M, N}), tx = npuk::tv_contig(x, NPU_DT_BF16, {M, K});
  npuk::linear_w4a8(c, to, tx, qw, sw, nullptr, N);
  c.submit();
  char name[32]; snprintf(name, sizeof name, "w4a8_m%lld", (long long)M);
  report(name, o, M, N * 2);
}

// abs_plus_one with the scalar operand at a chosen byte offset inside a page (torch_npu's konst blocks are not
// page aligned), compared with the CPU result
static void add_scalar_at(int64_t off) {
  const int64_t n = 4 * 7 * 128;
  float *y = alloc<float>(n), *z = alloc<float>(n);
  uint8_t *page = (uint8_t *)npurt::alloc64(3 * 4096);
  uint8_t *base = (uint8_t *)(((uintptr_t)page + 4095) & ~(uintptr_t)4095);
  float *k = (float *)(base + off);
  *k = 1.f;
  for (int64_t i = 0; i < n; i++) y[i] = fabsf(det(i, 3));
  Cmd c;
  TV ty = npuk::tv_contig(y, NPU_DT_F32, {4, 7, 128}), tz = npuk::tv_contig(z, NPU_DT_F32, {4, 7, 128});
  TV one = npuk::tv_scalar(k, NPU_DT_F32, tz);
  npuk::elementwise(c, NPU_V_ADD, tz, &ty, &one, nullptr, 1.f);
  c.submit();
  int64_t bad = 0, first = -1;
  for (int64_t i = 0; i < n; i++) if (z[i] != y[i] + 1.f) { if (first < 0) first = i; bad++; }
  printf("add_scalar_at 0x%03llx: %lld/%lld wrong (first %lld)%s\n", (long long)off, (long long)bad, (long long)n,
         (long long)first, bad ? "  DIFF" : "");
  g_fail += bad != 0;
}

#if defined(__linux__)
#include <sys/mman.h>
// abs_plus_one inside one large anonymous mapping (transparent huge pages, as PyTorch's heap), after the NPU has
// touched `pages` distinct 4 KB pages (TLB pressure); operands at torch-like spacing
static void add_scalar_thp(bool huge, int pages) {
  const size_t R = 64u << 20;
  uint8_t *r = (uint8_t *)mmap(nullptr, R + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  r = (uint8_t *)(((uintptr_t)r + (2u << 20) - 1) & ~(uintptr_t)((2u << 20) - 1));
  madvise(r, R, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  memset(r, 0, R);
  const int64_t n = 4 * 7 * 128;
  if (pages) {  // NPU copy across many pages first
    uint8_t *src = r + (32u << 20), *dst = r + (48u << 20);
    Cmd c;
    TV a = npuk::tv_contig(src, NPU_DT_U8, {(int64_t)pages * 4096}), b = npuk::tv_contig(dst, NPU_DT_U8, {(int64_t)pages * 4096});
    npuk::copy(c, b, a);
    c.submit();
  }
  float *z = (float *)(r + 0x2c000), *y = (float *)(r + 0x2f800), *k = (float *)(r + 0x109f800);
  *k = 1.f;
  for (int64_t i = 0; i < n; i++) y[i] = fabsf(det(i, 3));
  Cmd c;
  TV ty = npuk::tv_contig(y, NPU_DT_F32, {4, 7, 128}), tz = npuk::tv_contig(z, NPU_DT_F32, {4, 7, 128});
  TV one = npuk::tv_scalar(k, NPU_DT_F32, tz);
  npuk::elementwise(c, NPU_V_ADD, tz, &ty, &one, nullptr, 1.f);
  c.submit();
  int64_t bad = 0, first = -1;
  for (int64_t i = 0; i < n; i++) if (z[i] != y[i] + 1.f) { if (first < 0) first = i; bad++; }
  printf("add_scalar_thp huge=%d pages=%d: %lld/%lld wrong (first %lld)%s\n", huge, pages, (long long)bad,
         (long long)n, (long long)first, bad ? "  DIFF" : "");
  g_fail += bad != 0;
}
#endif

int main() {
  printf("kern_test (%s)\n", npu_host_is_emulated() ? "host emulation" : "Xnpu");
  abs_plus_one(NPU_DT_F32);
  abs_plus_one(NPU_DT_BF16);
  linear_cpubias_bf16();
  linear_bias_bf16();
  w4a8(5);
  w4a8(8);
  for (int64_t off : {0x0, 0x40, 0x7c0, 0x800, 0x804, 0xfc0, 0xffc}) add_scalar_at(off);
#if defined(__linux__)
  for (bool h : {false, true})
    for (int pg : {0, 64, 1024}) add_scalar_thp(h, pg);
  { FILE *f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r"); char b[128] = {};
    if (f) { fgets(b, sizeof b, f); fclose(f); } printf("thp: %s", b); }
#endif
  printf("kern_test done: %s\n", g_fail ? "FAIL" : "all match host emulation");
  return g_fail != 0;
}
