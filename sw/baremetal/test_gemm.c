// SoC-level GEMM test: W4A8 block-scaled GEMV (decode-like) and GEMM (prefill-like)
// vs functional-model results, with cycle counts.
#include "common.h"
#include "vectors_gemm.h"

static npu_desc_t d __attribute__((aligned(64)));

static void run(const char *name, int M, int N, int K, const int8_t *a, const uint8_t *b, const uint16_t *sa,
                const uint16_t *sb, float *c, const float *exp) {
  npu_gemm_args_t g = {0};
  g.M = M; g.N = N; g.K = K; g.A = a; g.B = b; g.SA = sa; g.SB = sb; g.C = c;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = K; g.ldb = K / 2; g.ldc = N * 4; g.ldsa = K / 32 * 2; g.ldsb = K / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(&d, &g);
  memset(c, 0, M * N * 4);
  uint64_t t0 = rdcycle();
  npu_exec(&d, 1);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  int bad = 0;
  for (int i = 0; i < M * N; i++) {
    uint32_t x, y;
    memcpy(&x, &c[i], 4); memcpy(&y, &exp[i], 4);
    if (x != y) { if (bad < 3) printf("  %s mismatch at %d: %08x vs %08x\n", name, i, x, y); bad++; }
  }
  uint64_t cyc = t1 - t0, wbytes = (uint64_t)N * K / 2 + (uint64_t)N * K / 32 * 2;
  printf("%s M=%d N=%d K=%d: %s status=%lu cycles=%lu  weight-bytes/cycle=%lu.%02lu  MACs/cycle=%lu\n", name, M, N, K,
         bad ? "FAIL" : "ok", (unsigned long)st, (unsigned long)cyc, (unsigned long)(wbytes / cyc),
         (unsigned long)(wbytes * 100 / cyc % 100), (unsigned long)((uint64_t)M * N * K / cyc));
  CHECK(bad == 0 && st == 0, "%s", name);
}

int main(void) {
  enable_rocc();
  run("gemv", GEMV_M, GEMV_N, GEMV_K, gemv_a, gemv_b, gemv_sa, gemv_sb, gemv_c, gemv_exp);
  // the same GEMV again: its weights are now L2-resident, so the stream is bound by the NPU's port, not DRAM
  run("gemv_warm", GEMV_M, GEMV_N, GEMV_K, gemv_a, gemv_b, gemv_sa, gemv_sb, gemv_c, gemv_exp);
  run("gemm", GEMM_M, GEMM_N, GEMM_K, gemm_a, gemm_b, gemm_sa, gemm_sb, gemm_c, gemm_exp);
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
