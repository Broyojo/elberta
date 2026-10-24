// NPU weight-stream bandwidth: a W4A8 GEMV (N=1024, K=2048: 1 MB of INT4 weights + 64 KB of scales) whose
// operands live at a fixed physical address outside the program image, so nothing touches them before the NPU
// (no BSS clearing: the first pass is cold, straight from memory). Second pass: the same weights again.
#include "common.h"
#define WN 1024
#define WK 2048
#define BASE 0x88000000ul   // 128 MB above DRAM_BASE: inside every configuration's memory
static int8_t a[WK] __attribute__((aligned(64)));
static uint16_t as[WK / 32] __attribute__((aligned(64)));
static float out[WN] __attribute__((aligned(64)));
static npu_desc_t d[1] __attribute__((aligned(64)));

int main(void) {
  enable_rocc();
  uint8_t *w = (uint8_t *)BASE;
  uint16_t *ws = (uint16_t *)(BASE + (size_t)WN * WK / 2);
  npu_gemm_args_t g = {0};
  g.M = 1; g.N = WN; g.K = WK; g.A = a; g.SA = as; g.B = w; g.SB = ws; g.C = out;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = WK; g.ldb = WK / 2; g.ldc = WN * 4; g.ldsa = WK / 32 * 2; g.ldsb = WK / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(&d[0], &g);
  uint64_t wb = (uint64_t)WN * WK / 2 + (uint64_t)WN * WK / 32 * 2;
  for (int pass = 0; pass < 2; pass++) {
    uint64_t t0 = rdcycle();
    npu_exec(d, 1);
    uint64_t st = npu_fence_sync();
    uint64_t c = rdcycle() - t0;
    CHECK(st == 0, "status %lx", (unsigned long)st);
    printf("%s pass: %lu weight bytes in %lu cycles = %lu.%02lu B/cycle\n", pass ? "second" : "cold", (unsigned long)wb,
           (unsigned long)c, (unsigned long)(wb / c), (unsigned long)(wb * 100 / c % 100));
  }
  printf(g_fail ? "TEST FAILED\n" : "TEST PASSED\n");
  return g_fail;
}
