// SoC-level test of the sequencer's GEMM K split (NPU_CAPS_KSPLIT): GEMMs whose A row exceeds the A buffer
// run as K chunks.  Case 1: W4A8 with block scales, ACCUM beta 0.5 and a bias (first chunk only).  Case 2: the
// attention P.V shape, int8 B stored K x N, K (the KV length) from a P-register.  The data make fp32
// accumulation exact in any order, so the expected C (sw/baremetal/gen_ksplit.py) holds for every A-buffer size.
#include "common.h"
#include "vectors_ksplit.h"

static npu_desc_t d __attribute__((aligned(64)));

static int compare(const char *name, const float *c, const float *exp, int n) {
  int bad = 0;
  for (int i = 0; i < n; i++) {
    uint32_t x, y;
    memcpy(&x, &c[i], 4); memcpy(&y, &exp[i], 4);
    if (x != y) { if (bad < 3) printf("  %s mismatch at %d: %08x vs %08x\n", name, i, x, y); bad++; }
  }
  return bad;
}

int main(void) {
  enable_rocc();
  uint64_t caps = npu_perf(NPU_PERF_CAPS);
  printf("caps=%016lx: A buffer %lu B, K split %d\n", (unsigned long)caps, (unsigned long)npu_caps_abuf_bytes(caps),
         (int)!!(caps & NPU_CAPS_KSPLIT));
  CHECK(npu_caps_abuf_bytes(caps) && (caps & NPU_CAPS_KSPLIT), "capability word");

  npu_gemm_args_t g = {0};
  g.M = K1_M; g.N = K1_N; g.K = K1_K; g.A = k1_a; g.B = k1_b; g.SA = k1_sa; g.SB = k1_sb; g.C = k1_c;
  g.bias = k1_bias; g.flags = NPU_GF_ACCUM;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = K1_K; g.ldb = K1_K / 2; g.ldc = K1_N * 4; g.ldsa = K1_K / 32 * 2; g.ldsb = K1_K / 32 * 2;
  g.alpha = 1.f; g.beta = 0.5f;
  npu_d_gemm(&d, &g);
  memcpy(k1_c, k1_c0, sizeof k1_c);
  uint64_t t0 = rdcycle();
  npu_exec(&d, 1);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  int bad = compare("w4a8", k1_c, k1_exp, K1_M * K1_N);
  printf("w4a8 accum M=%d N=%d K=%d: %s status=%lu cycles=%lu\n", K1_M, K1_N, K1_K, bad ? "FAIL" : "ok",
         (unsigned long)st, (unsigned long)(t1 - t0));
  CHECK(bad == 0 && st == 0, "w4a8 accum");

  memset(&g, 0, sizeof g);
  g.M = K2_G; g.N = K2_D; g.K = 1; g.batch = K2_H; g.A = k2_a; g.B = k2_v; g.SA = k2_sa; g.C = k2_c;
  g.flags = NPU_GF_B_KN; g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I8; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F32;
  g.lda = K2_L; g.ldb = K2_D; g.ldc = K2_D * 4; g.ldsa = K2_L / 32 * 4;
  g.bsA = K2_G * K2_L; g.bsB = K2_L * K2_D; g.bsC = K2_G * K2_D * 4; g.bsSA = K2_G * K2_L / 32 * 4;
  g.alpha = 1.f;
  npu_d_gemm(&d, &g);
  npu_d_indirect(&d, 4, 5);
  npu_setr(5, K2_KV);
  t0 = rdcycle();
  npu_exec(&d, 1);
  st = npu_fence_sync();
  t1 = rdcycle();
  bad = compare("pv", k2_c, k2_exp, K2_H * K2_G * K2_D);
  printf("pv KN heads=%d G=%d D=%d K=%d (P-register): %s status=%lu cycles=%lu\n", K2_H, K2_G, K2_D, K2_KV,
         bad ? "FAIL" : "ok", (unsigned long)st, (unsigned long)(t1 - t0));
  CHECK(bad == 0 && st == 0, "pv");
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
