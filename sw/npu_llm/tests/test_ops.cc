// Unit tests of the npu-llm microprograms (sw/ucode/npu_ucode.py, ids 0x300+)
// against scalar references, executed through the Xnpu host emulation.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "fileio.h"
#include "graph.h"
#include "npu_ucode_lib.h"
#include "tiles.h"

using namespace nl;

static int fails = 0;
static void check(const char *name, double err, double tol) {
  printf("%-28s max err %.3g  %s\n", name, err, err <= tol ? "ok" : "FAIL");
  if (!(err <= tol)) fails++;
}
static std::mt19937 rng(1);
static float rnd(float a = 1.f) { return std::uniform_real_distribution<float>(-a, a)(rng); }
static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// reference block-32 quantiser (quant_q8 semantics up to the rcp rounding)
static void ref_quant(const float *x, int n, int8_t *q, uint16_t *s) {
  for (int b = 0; b < (n + 31) / 32; b++) {
    float m = 0;
    for (int i = b * 32; i < std::min(n, b * 32 + 32); i++) m = std::max(m, std::fabs(x[i]));
    uint16_t h = f32_to_f16(m * (1.0f / 127.0f));
    s[b] = h;
    float sc = f16_to_f32(h);
    for (int i = b * 32; i < std::min(n, b * 32 + 32); i++)
      q[i] = sc == 0 ? 0 : (int8_t)std::max(-127.f, std::min(127.f, std::nearbyint(x[i] / sc)));
  }
}

int main() {
  Arena A;
  // ------------------------------------------------ rmsnorm_q8 vs rmsnorm + quant_q8
  {
    const int R = 5, C = 1024;
    float *x = A.alloc_t<float>(R * C), *w = A.alloc_t<float>(C), *y = A.alloc_t<float>(R * C);
    for (int i = 0; i < R * C; i++) x[i] = rnd(3);
    for (int i = 0; i < C; i++) w[i] = rnd(0.5);
    int8_t *q1 = A.alloc_t<int8_t>(R * C), *q2 = A.alloc_t<int8_t>(R * C);
    uint16_t *s1 = A.alloc_t<uint16_t>(R * C / 32), *s2 = A.alloc_t<uint16_t>(R * C / 32);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = R; v.cols = C; v.s0 = x; v.rs0 = C * 4; v.s1 = w; v.rs1 = 0;
    v.d = y; v.rsD = C * 4; v.imm0 = 1e-6f; v.imm1 = 1.f; v.imm3 = 1.f / C;
    g.vec(v);
    VecOp u;
    u.fn = NPU_V_QUANT_Q8; u.rows = R; u.cols = C; u.s0 = y; u.rs0 = C * 4;
    u.d = q1; u.dtD = NPU_DT_I8; u.rsD = C; u.s2 = s1; u.dt2 = NPU_DT_F16; u.rs2 = C / 32 * 2;
    g.vec(u);
    v.fn = NPU_V_RMSNORM_Q8; v.d = q2; v.dtD = NPU_DT_I8; v.rsD = C; v.s2 = s2; v.dt2 = NPU_DT_F16; v.rs2 = C / 32 * 2;
    g.vec(v);
    g.run();
    int bad = 0;
    for (int i = 0; i < R * C; i++) bad += q1[i] != q2[i];
    for (int i = 0; i < R * C / 32; i++) bad += s1[i] != s2[i];
    check("rmsnorm_q8 == rmsnorm+quant", bad, 0);
  }
  // ------------------------------------------------ swiglu_q8 / swiglu2
  {
    const int R = 3, I = 640;
    float *x = A.alloc_t<float>(R * 2 * I), *y = A.alloc_t<float>(R * I), *y2 = A.alloc_t<float>(R * I);
    for (int i = 0; i < R * 2 * I; i++) x[i] = rnd(4);
    int8_t *q1 = A.alloc_t<int8_t>(R * I), *q2 = A.alloc_t<int8_t>(R * I);
    uint16_t *s1 = A.alloc_t<uint16_t>(R * I / 32), *s2 = A.alloc_t<uint16_t>(R * I / 32);
    Graph g("t");
    VecOp v;  // library swiglu with two streams
    v.fn = NPU_V_SWIGLU; v.rows = R; v.cols = I; v.s0 = x; v.rs0 = 2 * I * 4; v.s1 = x + I; v.rs1 = 2 * I * 4;
    v.d = y; v.rsD = I * 4;
    g.vec(v);
    VecOp w2;
    w2.fn = NPU_V_SWIGLU2; w2.rows = R; w2.cols = 2 * I; w2.s0 = x; w2.rs0 = 2 * I * 4; w2.d = y2; w2.rsD = I * 4;
    g.vec(w2);
    VecOp u;
    u.fn = NPU_V_QUANT_Q8; u.rows = R; u.cols = I; u.s0 = y; u.rs0 = I * 4;
    u.d = q1; u.dtD = NPU_DT_I8; u.rsD = I; u.s2 = s1; u.dt2 = NPU_DT_F16; u.rs2 = I / 32 * 2;
    g.vec(u);
    VecOp w;
    w.fn = NPU_V_SWIGLU_Q8; w.rows = R; w.cols = 2 * I; w.s0 = x; w.rs0 = 2 * I * 4;
    w.d = q2; w.dtD = NPU_DT_I8; w.rsD = I; w.s2 = s2; w.dt2 = NPU_DT_F16; w.rs2 = I / 32 * 2;
    g.vec(w);
    g.run();
    int bad = 0;
    double e2 = 0;
    for (int i = 0; i < R * I; i++) { bad += q1[i] != q2[i]; e2 = std::max(e2, (double)std::fabs(y[i] - y2[i])); }
    for (int i = 0; i < R * I / 32; i++) bad += s1[i] != s2[i];
    check("swiglu_q8 == swiglu+quant", bad, 0);
    check("swiglu2 == swiglu", e2, 0);
  }
  // ------------------------------------------------ sigmul / sigmul_q8
  {
    const int R = 4, C = 256;
    float *x = A.alloc_t<float>(R * C), *gt = A.alloc_t<float>(R * C), *y = A.alloc_t<float>(R * C);
    for (int i = 0; i < R * C; i++) { x[i] = rnd(2); gt[i] = rnd(6); }
    int8_t *q = A.alloc_t<int8_t>(R * C);
    uint16_t *s = A.alloc_t<uint16_t>(R * C / 32);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_SIGMUL; v.rows = R; v.cols = C; v.s0 = x; v.rs0 = C * 4; v.s1 = gt; v.rs1 = C * 4; v.d = y; v.rsD = C * 4;
    g.vec(v);
    v.fn = NPU_V_SIGMUL_Q8; v.d = q; v.dtD = NPU_DT_I8; v.rsD = C; v.s2 = s; v.dt2 = NPU_DT_F16; v.rs2 = C / 32 * 2;
    g.vec(v);
    g.run();
    double e = 0;
    for (int i = 0; i < R * C; i++) e = std::max(e, std::fabs(y[i] - x[i] * sigm(gt[i])));
    check("sigmul", e, 1e-6);
    std::vector<int8_t> rq(R * C);
    std::vector<uint16_t> rs(R * C / 32);
    for (int r = 0; r < R; r++) ref_quant(y + r * C, C, rq.data() + r * C, rs.data() + r * C / 32);
    int bad = 0;
    for (int i = 0; i < R * C; i++) bad += std::abs(rq[i] - q[i]) > 1;
    check("sigmul_q8 vs ref quant", bad, 0);
  }
  // ------------------------------------------------ quant_q8_row
  {
    const int R = 6, C = 256;
    float *x = A.alloc_t<float>(R * C);
    for (int i = 0; i < R * C; i++) x[i] = rnd(5) * (i % 7 == 0 ? 3 : 1);
    int8_t *q = A.alloc_t<int8_t>(R * C);
    uint16_t *s = A.alloc_t<uint16_t>(R);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_QUANT_Q8_ROW; v.rows = R; v.cols = C; v.s0 = x; v.rs0 = C * 4;
    v.d = q; v.dtD = NPU_DT_I8; v.rsD = C; v.s2 = s; v.dt2 = NPU_DT_F16; v.rs2 = 2; v.cs2 = 1;
    g.vec(v);
    g.run();
    double e = 0;
    for (int r = 0; r < R; r++) {
      float m = 0;
      for (int c = 0; c < C; c++) m = std::max(m, std::fabs(x[r * C + c]));
      e = std::max(e, (double)std::fabs(f16_to_f32(s[r]) - f16_to_f32(f32_to_f16(m / 127.f))));
      for (int c = 0; c < C; c++) e = std::max(e, (double)std::fabs(q[r * C + c] * f16_to_f32(s[r]) - x[r * C + c]) / (m / 127.f) - 0.5);
    }
    check("quant_q8_row", e, 1e-3);
  }
  // ------------------------------------------------ conv2 + conv2_silu
  {
    const int T = 3, C = 384;
    float *win = A.alloc_t<float>((3 + T) * C), *w = A.alloc_t<float>(4 * C), *y = A.alloc_t<float>(T * C);
    for (int i = 0; i < (3 + T) * C; i++) win[i] = rnd(2);
    for (int i = 0; i < 4 * C; i++) w[i] = rnd(1);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_CONV2; v.rows = T; v.cols = 2 * C; v.s0 = win; v.rs0 = C * 4; v.s1 = w; v.rs1 = 0; v.d = y; v.rsD = C * 4;
    g.vec(v);
    v.fn = NPU_V_CONV2_SILU; v.s0 = win + 2 * C; v.s1 = w + 2 * C; v.s2 = y; v.rs2 = C * 4;
    g.vec(v);
    g.run();
    double e = 0;
    for (int t = 0; t < T; t++)
      for (int c = 0; c < C; c++) {
        double a = 0;
        for (int j = 0; j < 4; j++) a += (double)w[j * C + c] * win[(t + j) * C + c];
        e = std::max(e, std::fabs(y[t * C + c] - a * sigm(a)));
      }
    check("conv2 + conv2_silu", e, 2e-6);
  }
  // ------------------------------------------------ gdn_gate
  {
    const int Hv = 16, M = 3, W = 40;
    float *proj = A.alloc_t<float>(M * W), *gc = A.alloc_t<float>(2 * Hv), *out = A.alloc_t<float>(M * Hv * 2);
    for (int i = 0; i < M * W; i++) proj[i] = rnd(3);
    for (int h = 0; h < Hv; h++) { gc[h] = rnd(1); gc[Hv + h] = -std::exp(rnd(2)); }
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_GDN_GATE; v.rows = Hv; v.cols = 2 * Hv; v.batch = M;
    v.s0 = proj + 4; v.rs0 = 4; v.bs0 = W * 4;
    v.s1 = gc; v.rs1 = 4;
    v.d = out; v.rsD = 8; v.bsD = Hv * 8;
    v.s2 = out + 1; v.rs2 = 8; v.bs2 = Hv * 8;
    g.vec(v);
    g.run();
    double e = 0;
    for (int m = 0; m < M; m++)
      for (int h = 0; h < Hv; h++) {
        double a = proj[m * W + 4 + h], b = proj[m * W + 4 + Hv + h];
        double x = a + gc[h], sp = x > 20 ? x : std::log1p(std::exp(x));
        double gg = std::exp(gc[Hv + h] * sp), beta = sigm(b);
        e = std::max(e, std::fabs(out[(m * Hv + h) * 2] - gg) / std::max(1e-30, gg));
        e = std::max(e, std::fabs(out[(m * Hv + h) * 2 + 1] - beta));
      }
    check("gdn_gate", e, 5e-6);
  }
  // ------------------------------------------------ gdn_step (two tokens)
  {
    const int Hv = 4, Dk = 128, Dv = 64, pk = 2 * (Dk + 1);
    float *S = A.alloc_t<float>(Hv * Dv * (Dk + 1)), *S2 = A.alloc_t<float>(Hv * Dv * (Dk + 1));
    float *pack = A.alloc_t<float>(2 * Hv * pk), *vv = A.alloc_t<float>(2 * Hv * Dv);
    std::vector<double> ref((size_t)Hv * Dv * Dk);
    for (int h = 0; h < Hv; h++)
      for (int r = 0; r < Dv; r++) {
        S[(h * Dv + r) * (Dk + 1)] = 0;
        for (int c = 0; c < Dk; c++) {
          float val = rnd(0.5);
          S[(h * Dv + r) * (Dk + 1) + 1 + c] = val;
          ref[((size_t)h * Dv + r) * Dk + c] = val;
        }
      }
    for (int t = 0; t < 2; t++)
      for (int h = 0; h < Hv; h++) {
        float *p = pack + (t * Hv + h) * pk;
        double nk = 0, nq = 0;
        std::vector<float> k(Dk), q(Dk);
        for (int c = 0; c < Dk; c++) { k[c] = rnd(); q[c] = rnd(); nk += k[c] * k[c]; nq += q[c] * q[c]; }
        p[0] = (float)std::exp(-std::fabs(rnd(1)));
        p[Dk + 1] = (float)sigm(rnd(2));
        for (int c = 0; c < Dk; c++) { p[1 + c] = (float)(k[c] / std::sqrt(nk)); p[Dk + 2 + c] = (float)(q[c] / std::sqrt(nq)); }
        for (int r = 0; r < Dv; r++) vv[(t * Hv + h) * Dv + r] = rnd(1);
      }
    std::vector<float> v0(vv, vv + 2 * Hv * Dv);
    const float sc = 1.f / std::sqrt((float)Dk);
    Graph g("t");
    for (int t = 0; t < 2; t++) {
      VecOp v;
      v.fn = NPU_V_GDN_STEP; v.rows = Dv; v.cols = pk; v.batch = Hv;
      v.s0 = t == 0 ? S : S2; v.rs0 = (Dk + 1) * 4; v.bs0 = Dv * (Dk + 1) * 4;
      v.d = S2; v.rsD = v.rs0; v.bsD = v.bs0;
      v.s1 = pack + t * Hv * pk; v.rs1 = 0; v.bs1 = pk * 4;
      v.s2 = vv + t * Hv * Dv; v.rs2 = 4; v.cs2 = 0; v.bs2 = Dv * 4;
      v.imm0 = sc;
      g.vec(v);
    }
    g.run();
    double e = 0, eo = 0;
    for (int t = 0; t < 2; t++)
      for (int h = 0; h < Hv; h++) {
        const float *p = pack + (t * Hv + h) * pk;
        double gg = p[0], beta = p[Dk + 1];
        for (int r = 0; r < Dv; r++) {
          double *Sr = &ref[((size_t)h * Dv + r) * Dk];
          double m = 0;
          for (int c = 0; c < Dk; c++) m += Sr[c] * p[1 + c];
          double delta = beta * (v0[(t * Hv + h) * Dv + r] - gg * m);
          double o = 0;
          for (int c = 0; c < Dk; c++) { Sr[c] = gg * Sr[c] + delta * p[1 + c]; o += Sr[c] * p[Dk + 2 + c]; }
          eo = std::max(eo, std::fabs(o * sc - vv[(t * Hv + h) * Dv + r]));
        }
      }
    for (int h = 0; h < Hv; h++)
      for (int r = 0; r < Dv; r++) {
        e = std::max(e, (double)std::fabs(S2[(h * Dv + r) * (Dk + 1)]));  // pad stays 0
        for (int c = 0; c < Dk; c++) e = std::max(e, std::fabs(S2[(h * Dv + r) * (Dk + 1) + 1 + c] - ref[((size_t)h * Dv + r) * Dk + c]));
      }
    check("gdn_step state", e, 1e-5);
    check("gdn_step output", eo, 1e-5);
  }
  // ------------------------------------------------ rmsnorm_gated
  {
    const int Hv = 4, Dv = 128, M = 2;
    float *o = A.alloc_t<float>(M * Hv * Dv), *z = A.alloc_t<float>(M * Hv * Dv), *w = A.alloc_t<float>(Dv), *y = A.alloc_t<float>(M * Hv * Dv);
    for (int i = 0; i < M * Hv * Dv; i++) { o[i] = rnd(2); z[i] = rnd(4); }
    for (int i = 0; i < Dv; i++) w[i] = 1 + rnd(0.3);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_RMSNORM_GATED; v.rows = M * Hv; v.cols = Dv;
    v.s0 = o; v.rs0 = Dv * 4; v.s1 = z; v.rs1 = Dv * 4; v.s2 = w; v.rs2 = 0; v.d = y; v.rsD = Dv * 4;
    v.imm0 = 1e-6f; v.imm3 = 1.f / Dv;
    g.vec(v);
    g.run();
    double e = 0;
    for (int r = 0; r < M * Hv; r++) {
      double ss = 0;
      for (int c = 0; c < Dv; c++) ss += (double)o[r * Dv + c] * o[r * Dv + c];
      double inv = 1 / std::sqrt(ss / Dv + 1e-6);
      for (int c = 0; c < Dv; c++) {
        double zz = z[r * Dv + c];
        double ref = o[r * Dv + c] * inv * w[c] * zz * sigm(zz);
        e = std::max(e, std::fabs(ref - y[r * Dv + c]));
      }
    }
    check("rmsnorm_gated", e, 1e-5);
  }
  // ------------------------------------------------ softmax_win
  {
    const int R = 5, C = 40, H = 2;
    float *x = A.alloc_t<float>(H * R * C), *y = A.alloc_t<float>(H * R * C);
    for (int i = 0; i < H * R * C; i++) x[i] = rnd(3);
    const float lo = 3.f, hi = 30.f;
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_SOFTMAX_WIN; v.rows = R; v.cols = C; v.batch = H;
    v.s0 = x; v.rs0 = C * 4; v.bs0 = R * C * 4; v.d = y; v.rsD = C * 4; v.bsD = R * C * 4;
    v.imm0 = 0.5f; v.imm1 = lo; v.imm2 = hi;
    g.vec(v);
    g.run();
    double e = 0;
    for (int h = 0; h < H; h++)
      for (int r = 0; r < R; r++) {
        double mx = -1e30, sum = 0;
        for (int c = 0; c < C; c++) if (c >= r + lo && c <= r + hi) mx = std::max(mx, 0.5 * x[(h * R + r) * C + c]);
        for (int c = 0; c < C; c++) if (c >= r + lo && c <= r + hi) sum += std::exp(0.5 * x[(h * R + r) * C + c] - mx);
        for (int c = 0; c < C; c++) {
          double ref = (c >= r + lo && c <= r + hi) ? std::exp(0.5 * x[(h * R + r) * C + c] - mx) / sum : 0.0;
          e = std::max(e, std::fabs(ref - y[(h * R + r) * C + c]));
        }
      }
    check("softmax_win", e, 1e-6);
  }
  // ------------------------------------------------ rmsnorm_add / scale_add / geglu_q8
  {
    const int R = 3, C = 512;
    float *x = A.alloc_t<float>(R * C), *w = A.alloc_t<float>(C), *res = A.alloc_t<float>(R * C), *y = A.alloc_t<float>(R * C);
    std::vector<float> r0(R * C);
    for (int i = 0; i < R * C; i++) { x[i] = rnd(3); res[i] = r0[i] = rnd(10); }
    for (int i = 0; i < C; i++) w[i] = rnd(1);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_RMSNORM_ADD; v.rows = R; v.cols = C; v.s0 = x; v.rs0 = C * 4; v.s1 = w; v.rs1 = 0;
    v.s2 = res; v.rs2 = C * 4; v.d = res; v.rsD = C * 4; v.imm0 = 1e-6f; v.imm1 = 0.f; v.imm3 = 1.f / C;
    g.vec(v);
    VecOp u;
    u.fn = NPU_V_SCALE_ADD; u.rows = R; u.cols = C; u.s0 = x; u.rs0 = C * 4; u.s1 = r0.data(); u.rs1 = C * 4;
    u.d = y; u.rsD = C * 4; u.imm0 = 0.7f; u.imm1 = 3.f;
    g.vec(u);
    g.run();
    double e = 0, e2 = 0;
    for (int r = 0; r < R; r++) {
      double ss = 0;
      for (int c = 0; c < C; c++) ss += (double)x[r * C + c] * x[r * C + c];
      double inv = 1 / std::sqrt(ss / C + 1e-6);
      for (int c = 0; c < C; c++) {
        e = std::max(e, std::fabs(r0[r * C + c] + x[r * C + c] * inv * w[c] - res[r * C + c]));
        e2 = std::max(e2, std::fabs(0.7 * x[r * C + c] + 3.0 * r0[r * C + c] - y[r * C + c]));
      }
    }
    check("rmsnorm_add", e, 1e-5);
    check("scale_add", e2, 1e-5);
  }
  {
    const int R = 2, I = 320;
    float *x = A.alloc_t<float>(R * 2 * I), *y = A.alloc_t<float>(R * I);
    for (int i = 0; i < R * 2 * I; i++) x[i] = rnd(4);
    int8_t *q1 = A.alloc_t<int8_t>(R * I), *q2 = A.alloc_t<int8_t>(R * I);
    uint16_t *s1 = A.alloc_t<uint16_t>(R * I / 32), *s2 = A.alloc_t<uint16_t>(R * I / 32);
    Graph g("t");
    VecOp v;
    v.fn = NPU_V_GEGLU; v.rows = R; v.cols = I; v.s0 = x; v.rs0 = 2 * I * 4; v.s1 = x + I; v.rs1 = 2 * I * 4;
    v.d = y; v.rsD = I * 4;
    g.vec(v);
    VecOp u;
    u.fn = NPU_V_QUANT_Q8; u.rows = R; u.cols = I; u.s0 = y; u.rs0 = I * 4;
    u.d = q1; u.dtD = NPU_DT_I8; u.rsD = I; u.s2 = s1; u.dt2 = NPU_DT_F16; u.rs2 = I / 32 * 2;
    g.vec(u);
    VecOp w;
    w.fn = NPU_V_GEGLU_Q8; w.rows = R; w.cols = 2 * I; w.s0 = x; w.rs0 = 2 * I * 4;
    w.d = q2; w.dtD = NPU_DT_I8; w.rsD = I; w.s2 = s2; w.dt2 = NPU_DT_F16; w.rs2 = I / 32 * 2;
    g.vec(w);
    g.run();
    int bad = 0;
    for (int i = 0; i < R * I; i++) bad += q1[i] != q2[i];
    for (int i = 0; i < R * I / 32; i++) bad += s1[i] != s2[i];
    check("geglu_q8 == geglu+quant", bad, 0);
  }
  // ------------------------------------------------ gdn_delta_out / decay_mask / tri_unit / gdn_gate_log
  {
    const int H = 3, Dv = 128;
    float *up = A.alloc_t<float>(H * 2 * Dv), *v = A.alloc_t<float>(H * Dv), *sc = A.alloc_t<float>(H * 4 + 16);
    float *out = A.alloc_t<float>(H * 2 * Dv);
    for (int i = 0; i < H * 2 * Dv; i++) up[i] = rnd(2);
    for (int i = 0; i < H * Dv; i++) v[i] = rnd(2);
    for (int h = 0; h < H; h++) { sc[h * 4 + 1] = (float)sigm(rnd(2)); sc[h * 4 + 2] = rnd(1); sc[h * 4 + 3] = rnd(5); }
    Graph g("t");
    VecOp d;
    d.fn = NPU_V_GDN_DELTA_OUT; d.rows = H; d.cols = 2 * Dv;
    d.s0 = up; d.rs0 = 2 * Dv * 4; d.s1 = v; d.rs1 = Dv * 4; d.s2 = sc + 1; d.rs2 = 16; d.cs2 = 1;
    d.d = out; d.rsD = 2 * Dv * 4; d.imm0 = 0.125f;
    g.vec(d);
    const int C = 8, Hh = 2;
    float *cum = A.alloc_t<float>(Hh * C), *dm = A.alloc_t<float>(Hh * C * C), *x = A.alloc_t<float>(Hh * C * C),
          *tri = A.alloc_t<float>(Hh * C * C);
    for (int h = 0; h < Hh; h++) {
      float a = 0;
      for (int t = 0; t < C; t++) { a -= std::fabs(rnd(0.5)); cum[h * C + t] = a; }
    }
    for (int i = 0; i < Hh * C * C; i++) x[i] = rnd(1);
    VecOp m;
    m.fn = NPU_V_DECAY_MASK; m.rows = C; m.cols = C; m.batch = Hh;
    m.s0 = cum; m.rs0 = 4; m.cs0 = 0; m.bs0 = C * 4; m.s1 = cum; m.rs1 = 0; m.cs1 = 1; m.bs1 = C * 4;
    m.d = dm; m.rsD = C * 4; m.bsD = C * C * 4;
    g.vec(m);
    VecOp t;
    t.fn = NPU_V_TRI_UNIT; t.rows = C; t.cols = C; t.batch = Hh;
    t.s0 = x; t.rs0 = C * 4; t.bs0 = C * C * 4; t.s1 = dm; t.rs1 = C * 4; t.bs1 = C * C * 4;
    t.d = tri; t.rsD = C * 4; t.bsD = C * C * 4;
    g.vec(t);
    g.run();
    double e1 = 0, e2 = 0, e3 = 0;
    for (int h = 0; h < H; h++)
      for (int j = 0; j < Dv; j++) {
        double beta = sc[h * 4 + 1], kq = sc[h * 4 + 2];
        double delta = beta * (v[h * Dv + j] - up[h * 2 * Dv + j]);
        double o = 0.125 * (up[h * 2 * Dv + Dv + j] + kq * delta);
        e1 = std::max(e1, std::fabs(delta - out[h * 2 * Dv + j]) + std::fabs(o - out[h * 2 * Dv + Dv + j]));
      }
    for (int h = 0; h < Hh; h++)
      for (int r = 0; r < C; r++)
        for (int c2 = 0; c2 < C; c2++) {
          double ref = c2 <= r ? std::exp((double)cum[h * C + r] - cum[h * C + c2]) : 0.0;
          e2 = std::max(e2, std::fabs(ref - dm[(h * C + r) * C + c2]));
          double rt = c2 < r ? (double)x[(h * C + r) * C + c2] * dm[(h * C + r) * C + c2] : (c2 == r ? 1.0 : 0.0);
          e3 = std::max(e3, std::fabs(rt - tri[(h * C + r) * C + c2]));
        }
    check("gdn_delta_out", e1, 1e-5);
    check("decay_mask", e2, 1e-6);
    check("tri_unit", e3, 1e-6);
  }
  // ------------------------------------------------ softmax_pq2_dec vs exact softmax * vscale
  {
    for (int pass = 0; pass < 2; pass++) {
    const int R = 4, C = pass ? 1000 : 96;   // pass 0: normal-range scales -> quantisation bound applies
    float *x = A.alloc_t<float>(R * C);
    uint16_t *vs = A.alloc_t<uint16_t>(C);
    for (int i = 0; i < R * C; i++) x[i] = rnd(pass ? 6 : 1);
    for (int c = 0; c < C; c++) vs[c] = f32_to_f16(pass ? 0.01f + 0.05f * std::fabs(rnd(1)) : 0.5f + std::fabs(rnd(1)));
    int8_t *q1 = A.alloc_t<int8_t>(R * C), *q2 = A.alloc_t<int8_t>(R * C);
    uint16_t *s1 = A.alloc_t<uint16_t>(R * 32 + 8), *s2 = A.alloc_t<uint16_t>(R * 32 + 8);
    Graph g("t");
    for (int which = 0; which < 2; which++) {
      VecOp v;
      v.fn = which ? NPU_V_SOFTMAX_PQ2_DEC : NPU_V_SOFTMAX_PQ_DEC; v.rows = R; v.cols = C;
      v.s0 = x; v.rs0 = C * 4; v.s1 = vs; v.dt1 = NPU_DT_F16; v.rs1 = 0;
      v.d = which ? q2 : q1; v.dtD = NPU_DT_I8; v.rsD = C;
      v.s2 = which ? s2 : s1; v.dt2 = NPU_DT_F16; v.rs2 = 32 * 2;
      v.imm0 = 0.5f;
      g.vec(v);
    }
    g.run();
    double e1 = 0, e2 = 0;
    for (int r = 0; r < R; r++) {
      double mx = -1e30, sum = 0;
      for (int c = 0; c < C; c++) mx = std::max(mx, 0.5 * x[r * C + c]);
      for (int c = 0; c < C; c++) sum += std::exp(0.5 * x[r * C + c] - mx);
      for (int c = 0; c < C; c++) {
        double ref = std::exp(0.5 * x[r * C + c] - mx) / sum * f16_to_f32(vs[c]);
        double b = ref;  // per-block amax for the error bound
        int b0 = c / 32 * 32;
        for (int j = b0; j < std::min(C, b0 + 32); j++)
          b = std::max(b, std::exp(0.5 * x[r * C + j] - mx) / sum * f16_to_f32(vs[j]));
        e1 = std::max(e1, std::fabs(q1[r * C + c] * (double)f16_to_f32(s1[r * 32 + c / 32]) - ref) / b);
        e2 = std::max(e2, std::fabs(q2[r * C + c] * (double)f16_to_f32(s2[r * 32 + c / 32]) - ref) / b);
      }
    }
    printf("  (block-relative dequant error: pq_dec %.4f, pq2_dec %.4f; fp16 block scales of tiny P' are subnormal)\n", e1, e2);
    check("softmax_pq2_dec ~ pq_dec err", e2 - e1, 2e-3);
    if (!pass) check("softmax_pq2_dec rel blk err", e2, 0.0045);
    }
  }
  // ------------------------------------------------ tensor-parallel graph split (tiles.h) == one tile, bitwise
  // A column-split W4A8 GEMM whose A comes from a P-register (N not a multiple of the split), a batch-split
  // grouped FP32 GEMM with B from a P-register and a per-batch alpha vector, and a row-split VEC op.
  {
    const int M = 3, N = 320, K = 1024, NB = 6, BD = 2, D = 64, R = 20, C = 1024;
    int8_t *a = A.alloc_t<int8_t>(M * K);
    uint16_t *sa = A.alloc_t<uint16_t>(M * K / 32), *sb = A.alloc_t<uint16_t>(N * K / 32);
    uint8_t *b = A.alloc_t<uint8_t>(N * K / 2);
    for (int i = 0; i < M * K; i++) a[i] = (int8_t)(rng() % 255 - 127);
    for (int i = 0; i < N * K / 2; i++) b[i] = (uint8_t)rng();
    for (int i = 0; i < M * K / 32; i++) sa[i] = f32_to_f16(0.01f + 0.001f * (i % 7));
    for (int i = 0; i < N * K / 32; i++) sb[i] = f32_to_f16(0.02f + 0.001f * (i % 5));
    float *fa = A.alloc_t<float>(NB * D * D), *fb = A.alloc_t<float>(NB / BD * D * D), *al = A.alloc_t<float>(NB);
    for (int i = 0; i < NB * D * D; i++) fa[i] = rnd(1);
    for (int i = 0; i < NB / BD * D * D; i++) fb[i] = rnd(1);
    for (int i = 0; i < NB; i++) al[i] = 0.5f + 0.25f * i;
    float *x = A.alloc_t<float>(R * C), *w = A.alloc_t<float>(C);
    for (int i = 0; i < R * C; i++) x[i] = rnd(3);
    for (int i = 0; i < C; i++) w[i] = rnd(0.5);
    float *out[2][3];
    for (auto &o : out) { o[0] = A.alloc_t<float>(M * N); o[1] = A.alloc_t<float>(NB * D * D); o[2] = A.alloc_t<float>(R * C); }
    TileSplitStats st;
    for (int t = 0; t < 2; t++) {
      if (t == 1) set_tiles(3);
      psetr(20, (uint64_t)(uintptr_t)a);
      psetr(21, (uint64_t)(uintptr_t)fb);
      Graph g("tiles");
      GemmOp q;
      q.M = M; q.N = N; q.K = K; q.A = nullptr; q.SA = sa; q.B = b; q.SB = sb; q.C = out[t][0];
      q.dtA = NPU_DT_I8; q.dtB = NPU_DT_I4; q.dtC = NPU_DT_F32; q.dtS = NPU_DT_F16;
      q.lda = K; q.ldb = K / 2; q.ldc = N * 4; q.ldsa = K / 32 * 2; q.ldsb = K / 32 * 2;
      q.ind = {{6, 20}};
      g.gemm(q);
      GemmOp f;
      f.M = D; f.N = D; f.K = D; f.batch = NB; f.bdiv = BD; f.A = fa; f.B = nullptr; f.C = out[t][1];
      f.lda = D * 4; f.ldb = D * 4; f.ldc = D * 4; f.bsA = D * D * 4; f.bsB = D * D * 4; f.bsC = D * D * 4;
      f.flags = NPU_GF_ALPHA_VEC; f.svec = al; f.ind = {{10, 21}};
      g.gemm(f);
      VecOp v;
      v.fn = NPU_V_RMSNORM; v.rows = R; v.cols = C; v.s0 = x; v.rs0 = C * 4; v.s1 = w; v.rs1 = 0;
      v.d = out[t][2]; v.rsD = C * 4; v.imm0 = 1e-6f; v.imm1 = 1.f; v.imm3 = 1.f / C;
      g.vec(v);
      g.run();
      if (t == 1) split_tiles(std::vector<npu_desc_t>(g.descs(), g.descs() + g.size()), 3, tile_flags(), &st);
    }
    int bad = memcmp(out[0][0], out[1][0], M * N * 4) != 0;
    bad += memcmp(out[0][1], out[1][1], NB * D * D * 4) != 0;
    bad += memcmp(out[0][2], out[1][2], R * C * 4) != 0;
    printf("  (3 tiles: %d column-split, %d batch-split GEMMs, %d split VEC, %d barriers)\n", st.split_n, st.split_batch,
           st.split_vec, st.barriers);
    check("3-tile split graph == 1 tile (bitwise)", bad, 0);
    check("3-tile split kinds", 3 - ((st.split_n == 1) + (st.split_batch == 1) + (st.split_vec == 1)), 0);
  }
  printf("%s\n", fails ? "SOME TESTS FAILED" : "all tests passed");
  return fails ? 1 : 0;
}
