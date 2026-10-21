// Multi-port NPU bandwidth: every hart drives its own NPU (own tile, own master port) on the same L2-resident
// W4A8 GEMV. Hart 0 alone, then all harts at once: aggregate weight-bytes/cycle shows whether NPU memory
// bandwidth scales with ports (bit-exact check on every run).
#include "common.h"
#include "vectors_gemm.h"
#ifndef NCORES
#define NCORES 2
#endif
static float out[NCORES][GEMV_M * GEMV_N] __attribute__((aligned(64)));
static npu_desc_t d[NCORES] __attribute__((aligned(64)));
static volatile int arrive[NCORES], bad[NCORES], phase;
static volatile uint64_t cyc[NCORES], alone_cyc;

static int gemv(int h) {
  npu_gemm_args_t g = {0};
  g.M = GEMV_M; g.N = GEMV_N; g.K = GEMV_K; g.A = gemv_a; g.B = gemv_b; g.SA = gemv_sa; g.SB = gemv_sb; g.C = out[h];
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = GEMV_K; g.ldb = GEMV_K / 2; g.ldc = GEMV_N * 4; g.ldsa = GEMV_K / 32 * 2; g.ldsb = GEMV_K / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(&d[h], &g);
  uint64_t t0 = rdcycle();
  npu_exec(&d[h], 1);
  uint64_t st = npu_fence_sync();
  cyc[h] = rdcycle() - t0;
  int b = st != 0;
  for (int i = 0; i < GEMV_M * GEMV_N; i++) { uint32_t x, y; memcpy(&x, &out[h][i], 4); memcpy(&y, &gemv_exp[i], 4); b += x != y; }
  return b;
}

static void barrier(int h, int ph) {  // hart 0 releases phase ph once every hart arrived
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
  bad[h] += gemv(h);              // warm the L2
  barrier(h, 1);
  if (h == 0) { bad[h] += gemv(h); alone_cyc = cyc[0]; }  // one port alone
  barrier(h, 2);
  bad[h] += gemv(h);              // every port at once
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
  uint64_t wb = (uint64_t)GEMV_N * GEMV_K / 2 + (uint64_t)GEMV_N * GEMV_K / 32 * 2, worst = 0;
  printf("one port alone: %lu cycles, weight-bytes/cycle %lu.%02lu\n", (unsigned long)alone_cyc,
         (unsigned long)(wb / alone_cyc), (unsigned long)(wb * 100 / alone_cyc % 100));
  for (int h = 0; h < NCORES; h++) if (cyc[h] > worst) worst = cyc[h];
  for (int h = 0; h < NCORES; h++) printf("hart %d: %s, %lu cycles concurrent\n", h, bad[h] ? "FAIL" : "ok", (unsigned long)cyc[h]);
  printf("aggregate weight-bytes/cycle with %d ports: %lu.%02lu\n", NCORES, (unsigned long)(NCORES * wb / worst),
         (unsigned long)(NCORES * wb * 100 / worst % 100));
  int f = 0;
  for (int h = 0; h < NCORES; h++) f += bad[h] != 0;
  printf(f ? "TEST FAILED (%d)\n" : "TEST PASSED\n", f);
  return f;
}
