/* Smoke test of the Xnpu instructions under qemu-riscv64 (sw/qemu): every
 * funct7 is issued through the inline-asm encodings of sw/libnpu/npu_rocc.h.
 *
 *   riscv64-linux-gnu-gcc -O2 -static -I sw/libnpu -I npu/include sw/qemu/tests/xnpu_smoke.c -o xnpu_smoke
 *   qemu-riscv64 ./xnpu_smoke
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "npu_desc.h"
#include "npu_rocc.h"

#ifndef __riscv
#error "riscv64 only: this test issues the real custom-0 instructions"
#endif

static int fails;
#define CHECK(c, ...)                  \
  do {                                 \
    if (!(c)) {                        \
      printf("FAIL %d: ", __LINE__);   \
      printf(__VA_ARGS__);             \
      printf("\n");                    \
      fails++;                         \
    }                                  \
  } while (0)

int main(void) {
  /* SETR / GETR */
  npu_setr(5, 0x123456789abcdef0ull);
  CHECK(npu_getr(5) == 0x123456789abcdef0ull, "getr");
  CHECK(npu_status() == 0, "status");

  /* descriptors in ordinary memory: SETR, ADDR, STORER, LOADR; then COPY2D */
  static npu_desc_t d[8] __attribute__((aligned(64)));
  static uint64_t flag, src = 0xfeedfacecafebeefull;
  npu_d_reg(&d[0], NPU_OP_SETR, 7, 1000);
  npu_d_reg(&d[1], NPU_OP_ADDR, 7, 234);
  npu_d_reg(&d[2], NPU_OP_STORER, 7, (uint64_t)(uintptr_t)&flag);
  npu_d_reg(&d[3], NPU_OP_LOADR, 9, (uint64_t)(uintptr_t)&src);
  char a[3][40], b[3][48];
  for (int i = 0; i < 3; i++) for (int j = 0; j < 40; j++) a[i][j] = (char)(i * 40 + j);
  memset(b, 0, sizeof b);
  npu_d_copy2d(&d[4], 3, 40, a, b, 40, 48);
  npu_cfg(NPU_CFG_PERF_RESET, 0);
  npu_exec(d, 5);
  CHECK(npu_fence() == 0, "fence");
  CHECK(flag == 1234, "storer: %llu", (unsigned long long)flag);
  CHECK(npu_getr(9) == src, "loadr");
  int ok = 1;
  for (int i = 0; i < 3; i++) for (int j = 0; j < 40; j++) ok &= b[i][j] == (char)(i * 40 + j);
  CHECK(ok, "copy2d");
  CHECK(npu_perf(NPU_PERF_DESCS) == 5, "perf descs %llu", (unsigned long long)npu_perf(NPU_PERF_DESCS));
  CHECK(npu_perf(NPU_PERF_BYTES_WR) == 8 + 120, "perf bytes_wr %llu", (unsigned long long)npu_perf(NPU_PERF_BYTES_WR));

  /* FP32 GEMM 2x3 * (3x2)^T */
  float A[6] = {1, 2, 3, 4, 5, 6}, B[6] = {1, 0, -1, 2, 1, 0.5f}, C[4] = {0};
  npu_gemm_args_t g = {0};
  g.M = 2; g.N = 2; g.K = 3; g.A = A; g.B = B; g.C = C;
  g.dtA = g.dtB = g.dtC = NPU_DT_F32; g.dtS = NPU_DT_NONE;
  g.lda = 12; g.ldb = 12; g.ldc = 8; g.alpha = 1.0f;
  npu_d_gemm(&d[0], &g);
  npu_exec(d, 1);
  CHECK(npu_fence() == 0, "gemm fence");
  CHECK(C[0] == -2 && C[1] == 5.5f && C[2] == -2 && C[3] == 16, "gemm %g %g %g %g", C[0], C[1], C[2], C[3]);
  CHECK(npu_perf(NPU_PERF_FMACS) == 12, "perf fmacs %llu", (unsigned long long)npu_perf(NPU_PERF_FMACS));

  /* the NPU sees the process' virtual memory: a write to a PROT_READ page faults */
  void *ro = mmap(NULL, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  npu_d_reg(&d[0], NPU_OP_STORER, 7, (uint64_t)(uintptr_t)ro);
  npu_exec(d, 1);
  uint64_t e = npu_fence();
  CHECK(e != 0, "expected an access fault, fence = 0x%llx", (unsigned long long)e);
  CHECK(npu_fence() == 0, "error is cleared by fence");
  CHECK(*(volatile uint64_t *)ro == 0, "read-only page unchanged");

  printf("xnpu_smoke: %s (descs=%llu fmacs=%llu bytes_rd=%llu fault status=0x%llx)\n", fails ? "FAILED" : "OK",
         (unsigned long long)npu_perf(NPU_PERF_DESCS), (unsigned long long)npu_perf(NPU_PERF_FMACS),
         (unsigned long long)npu_perf(NPU_PERF_BYTES_RD), (unsigned long long)e);
  return fails != 0;
}
