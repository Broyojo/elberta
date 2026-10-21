// Tensor-parallel decode steps synchronised by the NPUs themselves (WAITR + STORER), no CPU in the loop.
// Each step is two dependent layers split by output columns across NCORES NPU tiles:
//   h1 = W1 x   (W4A8 GEMV, 1024 -> 256)        h2 = W2 h1   (FP32 GEMV, 256 -> 256, needs all of h1)
// After its slice of a layer an NPU bumps its own flag word (STORER of the step counter P1) and waits
// (WAITR) until every other tile's flag has reached the same step. STEPS steps run from one npu.exec per
// tile. Outputs are checked bit-exact against one NPU running the whole layers, and a WAITR on a word
// that never arrives must end with NPU_ERR_WAIT_TIMEOUT after its read budget.
#include "common.h"
#include "vectors_gemm.h"
#ifndef NCORES
#define NCORES 2
#endif
#define STEPS 4
#ifndef N2
#define N2 256
#endif
#ifdef TPSYNC_DEBUG  // progress markers from hart 0
#define MARK(...) printf(__VA_ARGS__)
#else
#define MARK(...)
#endif
#define MAXD (STEPS * (2 + 2 * (2 + NCORES)) + 1)
static float h1[GEMV_N] __attribute__((aligned(64)));
static float h2[N2] __attribute__((aligned(64)));
static float r1[GEMV_N] __attribute__((aligned(64)));
static float r2[N2] __attribute__((aligned(64)));
static float w2[N2 * GEMV_N] __attribute__((aligned(64)));
static volatile uint64_t flag[2][NCORES][8] __attribute__((aligned(64)));  // one cache line per tile and layer
static volatile uint64_t never[8] __attribute__((aligned(64)));
static npu_desc_t d[NCORES][MAXD] __attribute__((aligned(64)));
static int nd[NCORES];
static volatile int arrive[NCORES], bad[NCORES], phase;
static volatile uint64_t cyc[NCORES], alone_cyc;

static void l1(npu_desc_t *p, int n0, int n, float *out) {
  npu_gemm_args_t g = {0};
  g.M = 1; g.N = n; g.K = GEMV_K; g.A = gemv_a; g.SA = gemv_sa;
  g.B = gemv_b + (size_t)n0 * (GEMV_K / 2); g.SB = gemv_sb + (size_t)n0 * (GEMV_K / 32); g.C = out + n0;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = GEMV_K; g.ldb = GEMV_K / 2; g.ldc = GEMV_N * 4; g.ldsa = GEMV_K / 32 * 2; g.ldsb = GEMV_K / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(p, &g);
}
static void l2(npu_desc_t *p, int n0, int n, const float *in, float *out) {
  npu_gemm_args_t g = {0};
  g.M = 1; g.N = n; g.K = GEMV_N; g.A = in; g.B = w2 + (size_t)n0 * GEMV_N; g.C = out + n0;
  g.dtA = NPU_DT_F32; g.dtB = NPU_DT_F32; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = GEMV_N * 4; g.ldb = GEMV_N * 4; g.ldc = N2 * 4; g.alpha = 1.f;
  npu_d_gemm(p, &g);
}

// one tile's command buffer: per step  P1 += 1; L1 slice; flag[0][h] = P1; wait others; L2 slice; flag[1][h] = P1; wait others
static void build(int h) {
  const int p1 = GEMV_N / NCORES, p2 = N2 / NCORES;
  int k = 0;
  npu_d_reg(&d[h][k++], NPU_OP_SETR, 1, 0);
  for (int s = 0; s < STEPS; s++) {
    npu_d_reg(&d[h][k++], NPU_OP_ADDR, 1, 1);
    for (int L = 0; L < 2; L++) {
      if (L == 0) l1(&d[h][k++], h * p1, p1, h1);
      else l2(&d[h][k++], h * p2, p2, h1, h2);
      npu_d_reg(&d[h][k++], NPU_OP_STORER, 1, (uint64_t)(uintptr_t)flag[L][h]);
      for (int j = 0; j < NCORES; j++)
        if (j != h) npu_d_waitr(&d[h][k++], 1, flag[L][j], 16, 0);
    }
  }
  nd[h] = k;
}

static void barrier(int h, int ph) {
  arrive[h] = ph;
  __sync_synchronize();
  if (h == 0) {
    for (int i = 1; i < NCORES; i++) while (arrive[i] != ph);
    phase = ph;
  } else {
    while (phase != ph);
  }
  __sync_synchronize();
}

static void hart(int h) {
  enable_rocc();
  if (h == 0) {
    // reference: one NPU, whole layers, STEPS times
    npu_desc_t *r = d[0];
    for (int s = 0; s < STEPS; s++) { l1(&r[2 * s], 0, GEMV_N, r1); l2(&r[2 * s + 1], 0, N2, r1, r2); }
    MARK("init done\n");
    npu_exec(r, 2 * STEPS);
    npu_fence_sync();
    MARK("reference warm-up done\n");
    uint64_t t0 = rdcycle();
    npu_exec(r, 2 * STEPS);
    bad[0] += npu_fence_sync() != 0;
    alone_cyc = rdcycle() - t0;
    for (int L = 0; L < 2; L++) for (int j = 0; j < NCORES; j++) flag[L][j][0] = 0;
  }
  barrier(h, 1);
  build(h);
  barrier(h, 2);
  if (h == 0) MARK("tiles start (%d descriptors each)\n", nd[0]);
  uint64_t t0 = rdcycle();
  npu_exec(d[h], nd[h]);
  bad[h] += npu_fence_sync() != 0;
  cyc[h] = rdcycle() - t0;
  if (h == 0) MARK("tile 0 done\n");
  barrier(h, 3);
}

void __main(void) {
  uint64_t h; asm volatile("csrr %0, mhartid" : "=r"(h));
  if (h >= NCORES) while (1);
  hart((int)h);
  while (1);
}

int main(void) {
  uint32_t s = 12345;
  for (int i = 0; i < N2 * GEMV_N; i++) { s = s * 1103515245u + 12345u; w2[i] = (float)((int)(s >> 16 & 255) - 128) / 4096.f; }
  hart(0);
  uint64_t worst = 0;
  for (int h = 0; h < NCORES; h++) if (cyc[h] > worst) worst = cyc[h];
  int f = 0;
  for (int i = 0; i < GEMV_N; i++) { uint32_t x, y; memcpy(&x, &h1[i], 4); memcpy(&y, &r1[i], 4); f += x != y; }
  for (int i = 0; i < N2; i++) { uint32_t x, y; memcpy(&x, &h2[i], 4); memcpy(&y, &r2[i], 4); f += x != y; }
  for (int i = 0; i < GEMV_N; i++) { uint32_t x, y; memcpy(&x, &r1[i], 4); memcpy(&y, &gemv_exp[i], 4); f += x != y; }
  for (int L = 0; L < 2; L++) for (int h = 0; h < NCORES; h++) f += flag[L][h][0] != STEPS;
  for (int h = 0; h < NCORES; h++) f += bad[h];
  // a wait that never completes: 4 reads, then the timeout error bit, and the next descriptor still runs
  npu_desc_t t[2] __attribute__((aligned(64)));
  never[0] = 5;
  npu_d_reg(&t[0], NPU_OP_SETR, 2, 6);
  npu_d_waitr(&t[1], 2, never, 8, 4);
  uint64_t c0 = rdcycle();
  npu_exec(t, 2);
  uint64_t st = npu_fence_sync(), tc = rdcycle() - c0;
  f += st != NPU_ERR_WAIT_TIMEOUT;
  printf("one NPU, %d steps of both layers: %lu cycles (%lu per step)\n", STEPS, (unsigned long)alone_cyc,
         (unsigned long)(alone_cyc / STEPS));
  printf("%d NPUs, tensor-parallel, WAITR/STORER sync, one exec each: %lu cycles (%lu per step, %lu descriptors per tile)\n",
         NCORES, (unsigned long)worst, (unsigned long)(worst / STEPS), (unsigned long)nd[0]);
  printf("timeout wait: status %lu after %lu cycles\n", (unsigned long)st, (unsigned long)tc);
  printf(f ? "TEST FAILED (%d)\n" : "TEST PASSED\n", f);
  return f != 0;
}
