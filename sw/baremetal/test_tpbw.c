// Tensor-parallel NPU bandwidth: a W4A8 GEMV split by output columns across NPU tiles (each NPU streams its own
// slice of the weight matrix, as a tensor-parallel decode would), REPS descriptors per command buffer. Hart 0
// alone over all columns, then every hart on its slice at once; outputs checked bit-exact against the
// functional-model result.
#include "common.h"
#include "vectors_gemm.h"
#ifndef NCORES
#define NCORES 2
#endif
#define REPS 8
static float out[GEMV_M * GEMV_N] __attribute__((aligned(64)));
static npu_desc_t d[NCORES][REPS] __attribute__((aligned(64)));
static volatile int arrive[NCORES], bad[NCORES], phase;
static volatile uint64_t cyc[NCORES], alone_cyc;

static void build(int h, int n0, int n) {
  for (int r = 0; r < REPS; r++) {
    npu_gemm_args_t g = {0};
    g.M = GEMV_M; g.N = n; g.K = GEMV_K; g.A = gemv_a; g.SA = gemv_sa;
    g.B = gemv_b + (size_t)n0 * (GEMV_K / 2); g.SB = gemv_sb + (size_t)n0 * (GEMV_K / 32); g.C = out + n0;
    g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
    g.lda = GEMV_K; g.ldb = GEMV_K / 2; g.ldc = GEMV_N * 4; g.ldsa = GEMV_K / 32 * 2; g.ldsb = GEMV_K / 32 * 2; g.alpha = 1.f;
    npu_d_gemm(&d[h][r], &g);
  }
}

static uint64_t run(int h) {
  uint64_t t0 = rdcycle();
  npu_exec(d[h], REPS);
  uint64_t st = npu_fence_sync();
  uint64_t c = rdcycle() - t0;
  bad[h] += st != 0;
  return c;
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
  const int per = GEMV_N / NCORES;
  if (h == 0) { build(0, 0, GEMV_N); run(0); alone_cyc = run(0); }  // warm, then one NPU over all columns
  barrier(h, 1);
  build(h, h * per, per);
  run(h);                                                            // warm this slice
  barrier(h, 2);
  cyc[h] = run(h);                                                   // all NPUs, own slices, at once
  barrier(h, 3);
}

void __main(void) {
  uint64_t h; asm volatile("csrr %0, mhartid" : "=r"(h));
  if (h >= NCORES) while (1);
  hart((int)h);
  while (1);
}

int main(void) {
  hart(0);
  uint64_t wb = REPS * ((uint64_t)GEMV_N * GEMV_K / 2 + (uint64_t)GEMV_N * GEMV_K / 32 * 2), worst = 0;
  for (int h = 0; h < NCORES; h++) if (cyc[h] > worst) worst = cyc[h];
  int f = 0;
  for (int i = 0; i < GEMV_M * GEMV_N; i++) { uint32_t x, y; memcpy(&x, &out[i], 4); memcpy(&y, &gemv_exp[i], 4); f += x != y; }
  for (int h = 0; h < NCORES; h++) f += bad[h];
  printf("one NPU, all %d columns x %d: %lu cycles, %lu.%02lu weight-bytes/cycle\n", GEMV_N, REPS, (unsigned long)alone_cyc,
         (unsigned long)(wb / alone_cyc), (unsigned long)(wb * 100 / alone_cyc % 100));
  printf("%d NPUs, %d columns each: %lu cycles, %lu.%02lu weight-bytes/cycle aggregate\n", NCORES, GEMV_N / NCORES,
         (unsigned long)worst, (unsigned long)(wb / worst), (unsigned long)(wb * 100 / worst % 100));
  printf(f ? "TEST FAILED (%d)\n" : "TEST PASSED\n", f);
  return f != 0;
}
