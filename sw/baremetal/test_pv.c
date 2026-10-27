// Attention-shaped GEMM throughput: decode P.V over the KV cache as npu-llm issues it (G query heads of a KV head
// as the M rows, int8 P' with f32 block scales, V int8 / int4 stored K x N = one row per token), the same product
// with V stored transposed (N x K, one row per head dimension), and QK^T over an N x K int8 K cache.  Data are not
// checked (uninitialised memory above the program); this measures cycles and V/K bytes per cycle only.
#include "common.h"

#define L 4096
#define G 4
static npu_desc_t d __attribute__((aligned(64)));
static uint8_t *const BUF = (uint8_t *)0x88000000ul;  // above the program, below the end of every board / sim memory

static void run(const char *name, unsigned N, unsigned K, unsigned dtB, unsigned ldb, unsigned flags, uint64_t bbytes) {
  npu_gemm_args_t g = {0};
  g.M = G; g.N = N; g.K = K; g.batch = 1;
  g.A = BUF; g.SA = BUF + 0x10000; g.B = BUF + 0x100000; g.C = BUF + 0x20000;
  g.dtA = NPU_DT_I8; g.dtB = dtB; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F32; g.flags = flags;
  g.lda = K; g.ldb = ldb; g.ldc = N * 4; g.ldsa = K / 32 * 4;
  g.alpha = 1.f;
  npu_d_gemm(&d, &g);
  uint64_t t0 = rdcycle();
  npu_exec(&d, 1);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  uint64_t c = t1 - t0;
  printf("%-34s M=%d N=%u K=%u: status=%lu cycles=%lu  B-bytes/cycle=%lu.%02lu\n", name, G, N, K, (unsigned long)st,
         (unsigned long)c, (unsigned long)(bbytes / c), (unsigned long)(bbytes * 100 / c % 100));
  CHECK(st == 0, "%s status", name);
}

int main(void) {
  enable_rocc();
  uint64_t caps = npu_perf(NPU_PERF_CAPS);
  printf("caps=%016lx\n", (unsigned long)caps);
  for (int rep = 0; rep < 2; rep++) {  // second pass: warm TLB / L2 where the V slice fits
    printf("-- pass %d\n", rep);
    run("pv KN int8 D=256", 256, L, NPU_DT_I8, 256, NPU_GF_B_KN, (uint64_t)L * 256);
    run("pv KN int8 D=128", 128, L, NPU_DT_I8, 128, NPU_GF_B_KN, (uint64_t)L * 128);
    run("pv KN int4 D=256", 256, L, NPU_DT_I4, 128, NPU_GF_B_KN, (uint64_t)L * 128);
    run("pv NK int8 D=256 (V transposed)", 256, L, NPU_DT_I8, L, 0, (uint64_t)L * 256);
    run("qk NK int8 D=256 (K cache)", L, 256, NPU_DT_I8, 256, 0, (uint64_t)L * 256);
  }
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
