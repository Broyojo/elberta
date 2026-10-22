// Cold-DRAM bandwidth with several NPU tiles: a W4A8 GEMV over 4 MB of weights (larger than the L2), streamed
// once by one NPU, then split by output columns across NCORES NPUs (each streams its own 4 MB / NCORES slice).
// The weight values do not matter (zero-initialised memory); the check is the NPU status.
#include "common.h"
#ifndef NCORES
#define NCORES 2
#endif
#define WN 4096
#define WK 2048
static uint8_t w[WN * WK / 2] __attribute__((aligned(64)));   // 4 MB
static uint16_t ws[WN * WK / 32] __attribute__((aligned(64)));
static int8_t a[WK] __attribute__((aligned(64)));
static uint16_t as[WK / 32] __attribute__((aligned(64)));
static float out[WN] __attribute__((aligned(64)));
static npu_desc_t d[NCORES][2] __attribute__((aligned(64)));
static volatile int arrive[NCORES], bad[NCORES], phase;
static volatile uint64_t cyc[NCORES], alone_cyc;

static void build(int h, int n0, int n) {
  npu_gemm_args_t g = {0};
  g.M = 1; g.N = n; g.K = WK; g.A = a; g.SA = as;
  g.B = w + (size_t)n0 * (WK / 2); g.SB = ws + (size_t)n0 * (WK / 32); g.C = out + n0;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = WK; g.ldb = WK / 2; g.ldc = WN * 4; g.ldsa = WK / 32 * 2; g.ldsb = WK / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(&d[h][0], &g);
}

static uint64_t run(int h) {
  uint64_t t0 = rdcycle();
  npu_exec(d[h], 1);
  bad[h] += npu_fence_sync() != 0;
  return rdcycle() - t0;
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
  if (h == 0) { build(0, 0, WN); alone_cyc = run(0); }  // cold: first touch of the 4 MB
  // 4 MB > L2 and read in order, so the second pass misses again (the start was evicted before it is reused)
  barrier(h, 1);
  build(h, h * (WN / NCORES), WN / NCORES);
  barrier(h, 2);
  cyc[h] = run(h);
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
  uint64_t wb = (uint64_t)WN * WK / 2 + (uint64_t)WN * WK / 32 * 2, worst = 0;
  for (int h = 0; h < NCORES; h++) if (cyc[h] > worst) worst = cyc[h];
  int f = 0;
  for (int h = 0; h < NCORES; h++) f += bad[h];
  printf("cold DRAM, one NPU, %lu weight bytes: %lu cycles, %lu.%02lu B/cycle\n", (unsigned long)wb, (unsigned long)alone_cyc,
         (unsigned long)(wb / alone_cyc), (unsigned long)(wb * 100 / alone_cyc % 100));
  printf("cold DRAM, %d NPUs split by columns: %lu cycles, %lu.%02lu B/cycle aggregate\n", NCORES, (unsigned long)worst,
         (unsigned long)(wb / worst), (unsigned long)(wb * 100 / worst % 100));
  printf(f ? "TEST FAILED (%d)\n" : "TEST PASSED\n", f);
  return f != 0;
}
