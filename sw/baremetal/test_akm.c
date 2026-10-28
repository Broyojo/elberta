// SoC-level test of the GEMM A operand stored K x M (NPU_GF_A_KM, NPU_CAPS_AKM): the Gated-DeltaNet state update
// S = e S + (k d)^T V' of npu-llm's deferred verify, batched over (sequence, head) pairs.  The same update runs with
// A row-major ((k d)^T, M x K) and with A stored K x M (k d, K x M); both must equal a CPU reference.  Small-integer
// data make the fp32 sums exact in any order.  M = 96 spans several resident-row blocks on the small tiles.
#include "common.h"

#define NB 4
#define TM 96
#define TN 64
#define TK 4

static npu_desc_t d __attribute__((aligned(64)));
static float a_mk[NB][TM][TK] __attribute__((aligned(64)));  // (k d)^T
static float a_km[NB][TK][TM] __attribute__((aligned(64)));  // k d
static float b[NB][TK][TN] __attribute__((aligned(64)));
static float c0[NB][TM][TN] __attribute__((aligned(64)));
static float c1[NB][TM][TN] __attribute__((aligned(64)));
static float c2[NB][TM][TN] __attribute__((aligned(64)));
static float ref[NB][TM][TN];
static float e[NB] __attribute__((aligned(64)));

static int compare(const char *name, float *c) {
  int bad = 0;
  for (int i = 0; i < NB * TM * TN; i++) {
    uint32_t x, y;
    memcpy(&x, &c[i], 4); memcpy(&y, &((float *)ref)[i], 4);
    if (x != y) { if (bad < 3) printf("  %s mismatch at %d: %08x vs %08x\n", name, i, x, y); bad++; }
  }
  return bad;
}

static int run(const char *name, int km, float *c) {
  npu_gemm_args_t g = {0};
  g.M = TM; g.N = TN; g.K = TK; g.batch = NB;
  g.A = km ? (const void *)a_km : (const void *)a_mk;
  g.B = b; g.C = c; g.bias = e; g.sstride = 4;
  g.flags = NPU_GF_B_KN | NPU_GF_ACCUM | NPU_GF_BETA_VEC | (km ? NPU_GF_A_KM : 0);
  g.dtA = NPU_DT_F32; g.dtB = NPU_DT_F32; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_NONE;
  g.lda = km ? TM * 4 : TK * 4; g.ldb = TN * 4; g.ldc = TN * 4;
  g.bsA = TM * TK * 4; g.bsB = TK * TN * 4; g.bsC = TM * TN * 4;
  g.alpha = 1.f; g.beta = 1.f;
  npu_d_gemm(&d, &g);
  memcpy(c, c0, sizeof c0);
  uint64_t t0 = rdcycle();
  npu_exec(&d, 1);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  int bad = compare(name, c);
  printf("%s pairs=%d M=%d N=%d K=%d: %s status=%lu cycles=%lu\n", name, NB, TM, TN, TK, bad ? "FAIL" : "ok",
         (unsigned long)st, (unsigned long)(t1 - t0));
  return bad || st;
}

int main(void) {
  enable_rocc();
  uint64_t caps = npu_perf(NPU_PERF_CAPS);
  printf("caps=%016lx: A stored K x M %d\n", (unsigned long)caps, (int)!!(caps & NPU_CAPS_AKM));
  CHECK(caps & NPU_CAPS_AKM, "capability word");
  uint32_t s = 12345;
  for (int p = 0; p < NB; p++) {
    e[p] = (p & 1) ? 0.5f : 0.25f;
    for (int m = 0; m < TM; m++)
      for (int k = 0; k < TK; k++) {
        s = s * 1103515245u + 12345u;
        a_mk[p][m][k] = a_km[p][k][m] = (float)((int)((s >> 16) % 7) - 3);
      }
    for (int k = 0; k < TK; k++)
      for (int n = 0; n < TN; n++) { s = s * 1103515245u + 12345u; b[p][k][n] = (float)((int)((s >> 16) % 5) - 2); }
    for (int m = 0; m < TM; m++)
      for (int n = 0; n < TN; n++) {
        s = s * 1103515245u + 12345u;
        c0[p][m][n] = (float)((int)((s >> 16) % 9) - 4);
        float acc = 0.f;
        for (int k = 0; k < TK; k++) acc += a_mk[p][m][k] * b[p][k][n];
        ref[p][m][n] = acc + e[p] * c0[p][m][n];
      }
  }
  CHECK(run("update A M x K", 0, (float *)c1) == 0, "A row-major");
  CHECK(run("update A K x M", 1, (float *)c2) == 0, "A stored K x M");
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
