// Minimal VXU smoke test on the SoC: VEC ADD (exact) on a 3x300 view with row broadcast.
#include "common.h"
#include "npu_ucode_lib.h"
static float x[3 * 300] __attribute__((aligned(64))), b[300] __attribute__((aligned(64))), y[3 * 300] __attribute__((aligned(64)));
static uint64_t prog[NPU_UPROG_MAX] __attribute__((aligned(64)));
static npu_desc_t d __attribute__((aligned(64)));
int main(void) {
  enable_rocc();
  for (unsigned i = 0; i < NPU_UPROG_TABLE_LEN; i++)
    if (npu_uprog_table[i].fn == NPU_V_ADD) memcpy(prog, npu_uprog_table[i].prog, npu_uprog_table[i].len * 8);
  for (int i = 0; i < 900; i++) x[i] = (float)(i % 17) * 0.25f - 1.f;
  for (int i = 0; i < 300; i++) b[i] = (float)(i % 5);
  npu_vec_args_t v = {0};
  v.fn = NPU_V_ADD; v.rows = 3; v.cols = 300; v.src0 = x; v.src1 = b; v.dst = y; v.prog = prog;
  v.rs0 = 1200; v.rsD = 1200; v.cs0 = 1; v.cs1 = 1; v.csD = 1; v.imm0 = 1.f; v.dt1 = NPU_DT_F32; v.dt2 = NPU_DT_F32;
  npu_d_vec(&d, &v);
  printf("issuing VEC ADD\n");
  uint64_t t0 = rdcycle();
  npu_exec(&d, 1);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  int bad = 0;
  for (int r = 0; r < 3; r++) for (int c = 0; c < 300; c++) if (y[r * 300 + c] != x[r * 300 + c] + b[c]) bad++;
  printf("vec add: %s status=%lu cycles=%lu\n", bad ? "FAIL" : "ok", (unsigned long)st, (unsigned long)(t1 - t0));
  CHECK(bad == 0 && st == 0, "vec");
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
