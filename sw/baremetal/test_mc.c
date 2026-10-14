// Multi-hart: every hart drives its own NPU concurrently (W4A8 GEMV, bit-exact check).
#include "common.h"
#include "vectors_gemm.h"
#define NCORES 2
static float out[NCORES][GEMV_M * GEMV_N] __attribute__((aligned(64)));
static npu_desc_t d[NCORES] __attribute__((aligned(64)));
static volatile int done[NCORES], bad[NCORES];
static volatile uint64_t cyc[NCORES];

static int run_one(int h) {
  enable_rocc();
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

void __main(void) {  // secondary harts
  uint64_t h; asm volatile("csrr %0, mhartid" : "=r"(h));
  if (h >= NCORES) while (1);
  bad[h] = run_one((int)h);
  __sync_synchronize();
  done[h] = 1;
  while (1);
}

int main(void) {
  bad[0] = run_one(0);
  for (int h = 1; h < NCORES; h++) while (!done[h]);
  for (int h = 0; h < NCORES; h++) printf("hart %d: GEMV %s, %lu cycles\n", h, bad[h] ? "FAIL" : "ok", (unsigned long)cyc[h]);
  int f = 0;
  for (int h = 0; h < NCORES; h++) f += bad[h] != 0;
  printf(f ? "TEST FAILED (%d)\n" : "TEST PASSED\n", f);
  return f;
}
