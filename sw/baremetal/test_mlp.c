// One npu.exec runs a whole transformer MLP block (7 descriptors); bit-exact vs functional model.
#include "common.h"
#include "npu_ucode_lib.h"
#include "vectors_mlp.h"
#define T MLP_T
#define H MLP_H
#define I MLP_I
static float xn[T * H], gu[T * 2 * I], act[T * I], out[T * H];
static int8_t xq[T * H] __attribute__((aligned(64))), aq[T * I] __attribute__((aligned(64)));
static uint16_t xs[T * H / 32] __attribute__((aligned(64))), as_[T * I / 32] __attribute__((aligned(64)));
static npu_desc_t d[8] __attribute__((aligned(64)));
static uint64_t prog_rms[NPU_UPROG_MAX] __attribute__((aligned(64))), prog_q[NPU_UPROG_MAX] __attribute__((aligned(64))),
    prog_sw[NPU_UPROG_MAX] __attribute__((aligned(64)));
static void ld(uint64_t *dst, unsigned fn) {
  for (unsigned i = 0; i < NPU_UPROG_TABLE_LEN; i++)
    if (npu_uprog_table[i].fn == fn) { memcpy(dst, npu_uprog_table[i].prog, npu_uprog_table[i].len * 8); return; }
}
int main(void) {
  enable_rocc();
  ld(prog_rms, NPU_V_RMSNORM); ld(prog_q, NPU_V_QUANT_Q8); ld(prog_sw, NPU_V_SWIGLU);
  memcpy(out, mlp_x, sizeof(out));
  npu_vec_args_t v = {0};
  v.fn = NPU_V_RMSNORM; v.rows = T; v.cols = H; v.src0 = mlp_x; v.dst = xn; v.rs0 = H * 4; v.rsD = H * 4; v.cs0 = 1; v.csD = 1;
  v.src1 = mlp_wn; v.cs1 = 1; v.imm0 = 1e-6f; v.imm1 = 1.f; v.imm3 = 1.f / H; v.prog = prog_rms; v.dt1 = NPU_DT_F32; v.dt2 = NPU_DT_F32;
  npu_d_vec(&d[0], &v);
  npu_vec_args_t q = {0};
  q.fn = NPU_V_QUANT_Q8; q.rows = T; q.cols = H; q.src0 = xn; q.dst = xq; q.dtD = NPU_DT_I8; q.rs0 = H * 4; q.rsD = H; q.cs0 = 1; q.csD = 1;
  q.src2 = xs; q.dt2 = NPU_DT_F16; q.rs2 = H / 32 * 2; q.cs2 = 1; q.prog = prog_q;
  npu_d_vec(&d[1], &q);
  npu_gemm_args_t g = {0};
  g.M = T; g.N = 2 * I; g.K = H; g.A = xq; g.B = mlp_bgu; g.SA = xs; g.SB = mlp_sgu; g.C = gu;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = H; g.ldb = H / 2; g.ldc = 2 * I * 4; g.ldsa = H / 32 * 2; g.ldsb = H / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(&d[2], &g);
  npu_vec_args_t s = {0};
  s.fn = NPU_V_SWIGLU; s.rows = T; s.cols = I; s.src0 = gu; s.dst = act; s.rs0 = 2 * I * 4; s.rsD = I * 4; s.cs0 = 1; s.csD = 1;
  s.src1 = gu + I; s.rs1 = 2 * I * 4; s.cs1 = 1; s.prog = prog_sw; s.dt2 = NPU_DT_F32;
  npu_d_vec(&d[3], &s);
  q.cols = I; q.src0 = act; q.dst = aq; q.rs0 = I * 4; q.rsD = I; q.src2 = as_; q.rs2 = I / 32 * 2;
  npu_d_vec(&d[4], &q);
  g.N = H; g.K = I; g.A = aq; g.B = mlp_bd; g.SA = as_; g.SB = mlp_sd; g.C = out; g.lda = I; g.ldb = I / 2; g.ldc = H * 4;
  g.ldsa = I / 32 * 2; g.ldsb = I / 32 * 2; g.flags = NPU_GF_ACCUM; g.beta = 1.f;
  npu_d_gemm(&d[5], &g);
  uint64_t t0 = rdcycle();
  npu_exec(d, 6);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  int bad = 0;
  for (int i = 0; i < T * H; i++) {
    uint32_t a, b; memcpy(&a, &out[i], 4); memcpy(&b, &mlp_exp[i], 4);
    if (a != b) { if (bad < 4) printf("  mismatch %d: %08x vs %08x\n", i, a, b); bad++; }
  }
  printf("mlp block T=%d H=%d I=%d: %s status=%lu cycles=%lu descs=%lu macs=%lu vec_lane_ops=%lu\n", T, H, I, bad ? "FAIL" : "ok",
         (unsigned long)st, (unsigned long)(t1 - t0), (unsigned long)npu_perf(NPU_PERF_DESCS),
         (unsigned long)npu_perf(NPU_PERF_MACS), (unsigned long)npu_perf(NPU_PERF_VEC_ELEMS));
  CHECK(bad == 0 && st == 0, "mlp");
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
