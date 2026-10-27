// Gemma 4 text decoder on the NPU: sliding-window / global attention (head
// dims 256 / 512, proportional partial RoPE on global layers, k_eq_v), QK and
// V RMSNorm, attention scale 1, sandwich norms, GeGLU-tanh MLP, per-layer
// embeddings (E-models), KV sharing of the last layers, layer scalars and
// final-logit softcapping.
//
// Per-layer cache addresses (write position, sliding-window read start, KV
// sharing) come from a small per-sequence table in memory that the CPU fills
// each step; LOADR descriptors move them into P-registers right before use.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "engine.h"
#include "tiles.h"
#include "npu_rocc.h"
#include "npu_ucode_lib.h"

namespace nl {

namespace {
inline char *mp(void *p, int64_t off) { return static_cast<char *>(p) + off; }

// P-registers: per sequence (8 + 8b): full len, full causal offset, window N, window
// upper offset, window lower offset; shared scratch for LOADR'd cache addresses.
constexpr int R_LEN = 0, R_COFS = 1, R_WN = 2, R_WHI = 3, R_WLO = 4;
constexpr int P_KW = 56, P_KSW = 57, P_VW = 58, P_VSW = 59, P_KR = 60, P_KSR = 61, P_VR = 62, P_VSR = 63;
inline int sreg(int b, int k) { return 8 + 8 * b + k; }
constexpr int TAB = 8;  // table entries per layer: kw ksw vw vsw kr ksr vr vsr
}  // namespace

class Gemma4 : public Engine {
 public:
  Gemma4(const NlModel &m, const EngineOpts &o);
  ~Gemma4() override = default;

  int prefill(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr, bool mtp = false) override;
  std::vector<int32_t> decode(const std::vector<int> &seqs, const std::vector<int32_t> &toks,
                              std::vector<float> *logits = nullptr) override;
  std::vector<int32_t> verify(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr) override;
  void commit(int s, int n, int T) override;
  void reset(int s) override;
  Graph &step_graph(const std::vector<int> &seqs, int T, int mode) override;
  uint64_t weight_bytes() const override;
  std::string describe() const override;

 private:
  struct Cfg {
    int64_t H, L, V, Hq, Hkv, D, GD, W, ple, nshared;
    double eps, softcap, embed_scale, theta_s, theta_f, prf_f;
    bool keqv;
    std::vector<bool> full;
    std::vector<int> kvh, src, inter;  // per layer: kv heads, cache source layer, MLP width
    std::vector<float> scalar;
  } c;
  struct LW {
    const float *in_norm, *post_attn, *pre_ffw, *post_ffw, *qn, *kn, *ple_norm;
    Lin qkv, o, gu, down, ple_gate, ple_proj;
    bool shared;
  };
  std::vector<LW> lw_;
  Lin lm_head_, ple_mproj_;
  const void *embed_ = nullptr, *ple_embed_ = nullptr;
  float *embf_ = nullptr;  // dequantised embedding rows (embedding from the Q8 head)
  const float *final_norm_ = nullptr, *ple_pnorm_ = nullptr;
  int64_t Tmax_ = 0, Lmax_ = 0, Pmax_ = 0, Dmax_ = 0;
  float *aog_ = nullptr;  // grouped attention output, [head][t][D] per sequence
  float *h_, *proj_, *qn_, *kn_, *vn_, *ao_, *ot_, *hf_, *S_, *plp_, *pg_, *rope_s_, *rope_f_, *cs_s_, *cs_f_;
  // kv_rot: Hadamard matrices for the local / global head dims and the rotated q / k / v / attention output
  float *had_s_ = nullptr, *had_f_ = nullptr, *qr_ = nullptr, *kr_ = nullptr, *vr_ = nullptr, *ar_ = nullptr;
  uint16_t *emb_, *pe_, *qs_;
  float *ps_;  // P' block scales (f32: see engine.h)
  int8_t *q8_, *p8_;
  // per-sequence cache layout: per non-shared layer offsets into one block
  struct CacheL { int64_t k, ks, v, vs, krow, ksrow; };
  std::vector<CacheL> cl_;
  int64_t cache_bytes_ = 0;

  void alloc_seq(Seq &s);
  void fill_table(Seq &s, int T);
  bool banked_ = false;  // building a graph of more than 6 sequences: one shared scalar register bank
  void set_regs(int b, Seq &s, int T, bool regs = true);
  Act norm_act(Graph &g, const float *src, int64_t M, const float *w);
  void emit_layer(Graph &g, int l, int64_t M, int T, const std::vector<Seq *> &ss);
};

Gemma4::Gemma4(const NlModel &m, const EngineOpts &o) : Engine(m, o) {
  const Json &j = m.config();
  c.H = j["hidden"].i64(); c.L = j["layers"].i64(); c.V = j["vocab"].i64();
  c.Hq = j["n_heads"].i64(); c.Hkv = j["n_kv"].i64(); c.D = j["head_dim"].i64(); c.GD = j["g_head_dim"].i64();
  c.W = j["window"].i64(); c.ple = j["ple_dim"].i64(); c.nshared = j["kv_shared"].i64();
  c.eps = j["rms_eps"].num(); c.softcap = j["softcap"].num(); c.embed_scale = j["embed_scale"].num();
  c.theta_s = j["theta_s"].num(); c.theta_f = j["theta_f"].num(); c.prf_f = j["prf_f"].num();
  c.keqv = j["k_eq_v"].boolean();
  for (auto &t : j["layer_types"].a) c.full.push_back(t.str() == "full");
  for (auto &x : j["layer_kv_heads"].a) c.kvh.push_back((int)x.i64());
  for (auto &x : j["layer_inter"].a) c.inter.push_back((int)x.i64());
  for (auto &x : j["layer_scalar"].a) c.scalar.push_back((float)x.num());
  for (auto &e : j["eos"].a) eos.push_back((int)e.i64());
  arch = "gemma4";
  vocab = c.V;
  hidden = c.H;
  if (o_.max_seqs > 64) throw std::runtime_error("gemma4: at most 64 sequences");
  // KV sharing: shared layers read the cache of the last non-shared layer of the same type
  const int64_t first_shared = c.nshared > 0 ? c.L - c.nshared : c.L;
  c.src.resize((size_t)c.L);
  for (int64_t l = 0; l < c.L; l++) {
    if (l < first_shared) { c.src[(size_t)l] = (int)l; continue; }
    int s = -1;
    for (int64_t p = first_shared - 1; p >= 0; p--)
      if (c.full[(size_t)p] == c.full[(size_t)l]) { s = (int)p; break; }
    c.src[(size_t)l] = s;
    c.kvh[(size_t)l] = c.kvh[(size_t)s];
  }
  // weights
  lw_.resize((size_t)c.L);
  for (int64_t l = 0; l < c.L; l++) {
    std::string p = "l" + std::to_string(l);
    LW &w = lw_[(size_t)l];
    w.shared = l >= first_shared;
    w.in_norm = f32(p + ".in_norm"); w.post_attn = f32(p + ".post_attn_norm");
    w.pre_ffw = f32(p + ".pre_ffw_norm"); w.post_ffw = f32(p + ".post_ffw_norm");
    w.qn = f32(p + ".q_norm");
    w.kn = w.shared ? nullptr : f32(p + ".k_norm");
    w.qkv = lin(w.shared ? p + ".q" : p + ".qkv");
    w.o = lin(p + ".o_proj"); w.gu = lin(p + ".gate_up"); w.down = lin(p + ".down");
    if (c.ple) {
      w.ple_gate = lin(p + ".ple_gate"); w.ple_proj = lin(p + ".ple_proj"); w.ple_norm = f32(p + ".ple_norm");
    }
  }
  wfmt = lw_[0].gu.fmt;
  lm_head_ = lin("lm_head");
  final_norm_ = f32("final_norm");
  if (m.has("embed")) {
    embed_ = m.get("embed").data;
    if (m.get("embed").dtype != "bf16") throw std::runtime_error("gemma4: bf16 embedding expected");
  } else if (lm_head_.fmt != WF_Q8 || c.H % 32) {
    throw std::runtime_error("gemma4: an embedding from the head needs a Q8 LM head");
  }
  if (c.ple) {
    ple_embed_ = m.get("ple_embed").data;
    ple_mproj_ = lin("ple_model_proj");
    ple_pnorm_ = f32("ple_proj_norm");
  }
  // buffers
  const int64_t H = c.H;
  Dmax_ = std::max(c.D, c.GD);
  Tmax_ = std::max<int64_t>(o_.prefill_chunk, o_.max_draft + 1);
  const int64_t M = std::max<int64_t>(Tmax_, (int64_t)o_.max_seqs * (o_.max_draft + 1));
  Lmax_ = (o_.max_ctx + 31) / 32 * 32;
  int64_t maxI = 0, maxW = 0;
  for (auto &w : lw_) { maxI = std::max(maxI, w.down.K); maxW = std::max(maxW, w.qkv.N); }
  Pmax_ = std::max(maxW, 2 * maxI);
  alloc_common(M, std::max<int64_t>({H, maxI, c.Hq * Dmax_, c.ple * c.L}), M);
  h_ = arena_.alloc_t<float>((size_t)(M * H));
  emb_ = arena_.alloc_t<uint16_t>((size_t)(M * H));  // bf16 rows, or int8 rows + fp16 block scales (embedding from head)
  if (!embed_) embf_ = arena_.alloc_t<float>((size_t)(M * H));
  proj_ = arena_.alloc_t<float>((size_t)(M * Pmax_));
  qn_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
  kn_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
  vn_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
  q8_ = arena_.alloc_t<int8_t>((size_t)(M * c.Hq * Dmax_));
  qs_ = arena_.alloc_t<uint16_t>((size_t)(M * c.Hq * Dmax_ / 32));
  ao_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
  aog_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
  if (o_.kv_rot) {
    auto had = [&](int64_t D) {
      if (D & (D - 1)) throw std::runtime_error("--kv-rot needs power-of-two head dims");
      float *h = arena_.alloc_t<float>((size_t)(D * D));
      const float sc = 1.f / std::sqrt((float)D);
      for (int64_t i = 0; i < D; i++)
        for (int64_t j = 0; j < D; j++) h[i * D + j] = (__builtin_popcountll((uint64_t)(i & j)) & 1) ? -sc : sc;
      return h;
    };
    had_s_ = had(c.D);
    had_f_ = had(c.GD);
    qr_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
    kr_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
    vr_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
    ar_ = arena_.alloc_t<float>((size_t)(M * c.Hq * Dmax_));
  }
  ot_ = arena_.alloc_t<float>((size_t)(M * H));
  hf_ = arena_.alloc_t<float>((size_t)(M * H));
  S_ = arena_.alloc_t<float>((size_t)(c.Hq * Tmax_ * Lmax_));
  p8_ = arena_.alloc_t<int8_t>((size_t)(c.Hq * Tmax_ * Lmax_));
  ps_ = arena_.alloc_t<float>((size_t)(c.Hq * Tmax_ * Lmax_ / 32));
  if (c.ple) {
    plp_ = arena_.alloc_t<float>((size_t)(M * c.L * c.ple));
    pe_ = arena_.alloc_t<uint16_t>((size_t)(M * c.L * c.ple));
    pg_ = arena_.alloc_t<float>((size_t)(M * c.ple * 2));
  }
  // RoPE tables: [pos][D] = cos[D/2] | sin[D/2] (sliding: default, full: proportional)
  rope_s_ = arena_.alloc_t<float>((size_t)(Lmax_ * c.D));
  rope_f_ = arena_.alloc_t<float>((size_t)(Lmax_ * c.GD));
  cs_s_ = arena_.alloc_t<float>((size_t)(M * c.D));
  cs_f_ = arena_.alloc_t<float>((size_t)(M * c.GD));
  const int64_t angles_f = (int64_t)(c.prf_f * c.GD / 2);
  for (int64_t p = 0; p < Lmax_; p++) {
    for (int64_t i = 0; i < c.D / 2; i++) {
      float inv = (float)(1.0 / std::pow(c.theta_s, (double)(2 * i) / (double)c.D));
      float a = (float)p * inv;
      rope_s_[p * c.D + i] = (float)std::cos((double)a);
      rope_s_[p * c.D + c.D / 2 + i] = (float)std::sin((double)a);
    }
    for (int64_t i = 0; i < c.GD / 2; i++) {
      float inv = i < angles_f ? (float)(1.0 / std::pow(c.theta_f, (double)(2 * i) / (double)c.GD)) : 0.f;
      float a = (float)p * inv;
      rope_f_[p * c.GD + i] = (float)std::cos((double)a);
      rope_f_[p * c.GD + c.GD / 2 + i] = (float)std::sin((double)a);
    }
  }
  // cache layout (non-shared layers only)
  cl_.resize((size_t)c.L);
  int64_t off = 0;
  for (int64_t l = 0; l < c.L; l++) {
    if (lw_[(size_t)l].shared) continue;
    const int64_t D = c.full[(size_t)l] ? c.GD : c.D, kv = c.kvh[(size_t)l];
    CacheL &x = cl_[(size_t)l];
    x.krow = kv_row(D);
    x.ksrow = o_.kv8 ? D / 32 * 2 : 0;
    x.k = off; off += kv * Lmax_ * x.krow;
    x.v = off; off += kv * Lmax_ * x.krow;
    off = (off + 63) & ~63ll;
    x.ks = off; off += kv * Lmax_ * x.ksrow;
    x.vs = off; off += o_.kv8 ? kv * Lmax_ * 2 : 0;
    off = (off + 63) & ~63ll;
  }
  cache_bytes_ = off;
  seqs_.resize((size_t)o_.max_seqs);
  for (auto &s : seqs_) alloc_seq(s);
}

void Gemma4::alloc_seq(Seq &s) {
  s.k = arena_.alloc((size_t)cache_bytes_);
  // address table, then the scalar registers {len, cofs, wn, whi, wlo} (LOADed by graphs of > 6 sequences)
  s.dn = static_cast<float *>(arena_.alloc((size_t)((c.L * TAB + 8) * 8)));
}

void Gemma4::reset(int si) {
  Seq &s = seqs_[(size_t)si];
  s.pos = 0;
  s.hist.clear();
}

uint64_t Gemma4::weight_bytes() const {
  uint64_t b = lm_head_.bytes() + ple_mproj_.bytes();
  for (auto &w : lw_) b += w.qkv.bytes() + w.o.bytes() + w.gu.bytes() + w.down.bytes() + w.ple_gate.bytes() + w.ple_proj.bytes();
  return b;
}

std::string Gemma4::describe() const {
  int nf = 0;
  for (bool f : c.full) nf += f;
  char b[256];
  snprintf(b, sizeof b, "Gemma4 H=%lld L=%lld (%d global, %lld sliding W=%lld) V=%lld heads %lld kv %lld D %lld/%lld%s%s",
           (long long)c.H, (long long)c.L, nf, (long long)(c.L - nf), (long long)c.W, (long long)c.V, (long long)c.Hq,
           (long long)c.Hkv, (long long)c.D, (long long)c.GD, c.ple ? ", PLE" : "", c.keqv ? ", k_eq_v" : "");
  return b;
}

// ------------------------------------------------------------- per step ---
// address table: for every layer, write addresses at position pos and read
// bases (sliding layers: start of the window of the first new token).
void Gemma4::fill_table(Seq &s, int T) {
  auto *tab = reinterpret_cast<uint64_t *>(s.dn);
  const int64_t pos = s.pos;
  const int64_t s0 = std::max<int64_t>(0, pos - c.W + 1);
  for (int64_t l = 0; l < c.L; l++) {
    const CacheL &x = cl_[(size_t)c.src[(size_t)l]];
    const int64_t rs = c.full[(size_t)l] ? 0 : s0;
    uint64_t *e = tab + l * TAB;
    e[0] = (uint64_t)(uintptr_t)mp(s.k, x.k + pos * x.krow);
    e[1] = (uint64_t)(uintptr_t)mp(s.k, x.ks + pos * x.ksrow);
    e[2] = (uint64_t)(uintptr_t)mp(s.k, x.v + pos * x.krow);
    e[3] = (uint64_t)(uintptr_t)mp(s.k, x.vs + pos * 2);
    e[4] = (uint64_t)(uintptr_t)mp(s.k, x.k + rs * x.krow);
    e[5] = (uint64_t)(uintptr_t)mp(s.k, x.ks + rs * x.ksrow);
    e[6] = (uint64_t)(uintptr_t)mp(s.k, x.v + rs * x.krow);
    e[7] = (uint64_t)(uintptr_t)mp(s.k, x.vs + rs * 2);
  }
  (void)T;
}

void Gemma4::set_regs(int b, Seq &s, int T, bool regs) {
  const int64_t pos = s.pos, s0 = std::max<int64_t>(0, pos - c.W + 1);
  uint64_t *sc = reinterpret_cast<uint64_t *>(s.dn) + c.L * TAB;
  sc[R_LEN] = (uint64_t)(pos + T);
  sc[R_COFS] = (uint64_t)npu_f2u((float)pos);
  sc[R_WN] = (uint64_t)(pos + T - s0);
  sc[R_WHI] = (uint64_t)npu_f2u((float)(pos - s0));
  sc[R_WLO] = (uint64_t)npu_f2u((float)(pos - c.W + 1 - s0));
  if (regs)
    for (int k = 0; k < 5; k++) psetr(sreg(b, k), sc[k]);
  fill_table(s, T);
}

// Gemma RMSNorm: x * rsqrt(mean x^2 + eps) * w  (direct weight)
Act Gemma4::norm_act(Graph &g, const float *src, int64_t M, const float *w) {
  const int64_t H = c.H;
  VecOp v;
  v.rows = M; v.cols = H;
  v.s0 = src; v.rs0 = H * 4;
  v.s1 = w; v.rs1 = 0;
  v.imm0 = (float)c.eps; v.imm1 = 0.f; v.imm3 = 1.f / (float)H;
  Act a;
  if (lw_[0].gu.is_int()) {
    v.fn = NPU_V_RMSNORM_Q8;
    v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = H;
    v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = H / 32 * 2;
    a.q = xq_; a.s = xs_; a.ldq = H; a.lds = H / 32 * 2;
  } else {
    v.fn = NPU_V_RMSNORM;
    v.d = xf_; v.rsD = H * 4;
    a.f = xf_; a.ldf = H * 4;
  }
  g.vec(v);
  return a;
}

void Gemma4::emit_layer(Graph &g, int l, int64_t M, int T, const std::vector<Seq *> &ss) {
  const LW &w = lw_[(size_t)l];
  const bool full = c.full[(size_t)l];
  const int64_t H = c.H, Hq = c.Hq, D = full ? c.GD : c.D, kvh = c.kvh[(size_t)l], G = Hq / kvh, L = Lmax_;
  const int64_t Wl = w.qkv.N;
  const bool qi = w.gu.is_int();
  const float *cs = full ? cs_f_ : cs_s_;
  auto post_add = [&](const float *norm_w) {  // h += rmsnorm(ot) * w
    VecOp v;
    v.fn = NPU_V_RMSNORM_ADD; v.rows = M; v.cols = H;
    v.s0 = ot_; v.rs0 = H * 4; v.s1 = norm_w; v.rs1 = 0;
    v.s2 = h_; v.rs2 = H * 4; v.d = h_; v.rsD = H * 4;
    v.imm0 = (float)c.eps; v.imm1 = 0.f; v.imm3 = 1.f / (float)H;
    g.vec(v);
  };
  auto act_of = [&](const float *src, int64_t K, int64_t ld) {
    if (qi) return quant_act(g, src, ld, M, K);
    Act a; a.f = src; a.ldf = ld;
    return a;
  };
  // ---- attention
  g.label("attn.norm", l);
  Act a = norm_act(g, h_, M, w.in_norm);
  g.label("attn.qkv", l);
  linear(g, w.qkv, M, a, proj_, Wl * 4, false);
  g.label("attn.qk_norm", l);
  auto head_norm = [&](const float *src, int64_t rows, int64_t rs, float *dst, const float *nw) {
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = rows; v.cols = D; v.batch = M;
    v.s0 = src; v.rs0 = rs; v.bs0 = Wl * 4;
    v.s1 = nw; v.rs1 = 0;
    v.d = dst; v.rsD = D * 4; v.bsD = rows * D * 4;
    v.imm0 = (float)c.eps; v.imm1 = nw ? 0.f : 1.f; v.imm3 = 1.f / (float)D;
    g.vec(v);
  };
  auto rope = [&](float *x, int64_t rows) {
    VecOp v;
    v.fn = NPU_V_ROPE; v.rows = rows; v.cols = D; v.batch = M;
    v.s0 = x; v.rs0 = D * 4; v.bs0 = rows * D * 4;
    v.d = x; v.rsD = D * 4; v.bsD = rows * D * 4;
    v.s1 = cs; v.rs1 = 0; v.bs1 = D * 4;
    v.s2 = cs + D / 2; v.rs2 = 0; v.bs2 = D * 4;
    g.vec(v);
  };
  head_norm(proj_, Hq, D * 4, qn_, w.qn);
  if (!w.shared) {
    head_norm(proj_ + Hq * D, kvh, D * 4, kn_, w.kn);
    const float *vsrc = Wl > Hq * D + kvh * D ? proj_ + Hq * D + kvh * D : proj_ + Hq * D;  // k_eq_v: raw k
    head_norm(vsrc, kvh, D * 4, vn_, nullptr);  // v_norm: no scale
  }
  g.label("attn.rope", l);
  rope(qn_, Hq);
  if (!w.shared) rope(kn_, kvh);
  // kv_rot: q' = qH, k' = kH, v' = vH per head (see Qwen35); KV-shared layers rotate q only (their cache source
  // layer stored rotated K/V)
  const float *qsrc = qn_, *ksrc = kn_, *vsrc_n = vn_;
  const float *hadm = full ? had_f_ : had_s_;
  auto rot = [&](const float *A, int64_t rows, float *C) {
    GemmOp r;
    r.M = rows; r.N = D; r.K = D;
    r.A = A; r.lda = D * 4; r.B = hadm; r.ldb = D * 4; r.C = C; r.ldc = D * 4;
    g.gemm(r);
  };
  if (o_.kv_rot) {
    g.label("attn.kv_rot", l);
    rot(qn_, M * Hq, qr_);
    qsrc = qr_;
    if (!w.shared) {
      rot(kn_, M * kvh, kr_);
      rot(vn_, M * kvh, vr_);
      ksrc = kr_; vsrc_n = vr_;
    }
  }
  // T > 1 (prefill, speculative verify) with the int8 KV cache: a KV head's G query heads x T rows are the M rows of
  // one QK and one P.V GEMM (K / V streamed once per block of resident rows instead of once per query head), the
  // fused masked softmax + P' quantiser in between (causal for global layers, windowed for sliding ones); q is
  // quantised per sequence into [head][t][D], the output rows [head][t] copied back to [t][head] (as Qwen35).
  const bool grouped = o_.kv8 && T > 1;
  if (o_.kv8 && !grouped) {
    g.label("attn.q_quant", l);
    VecOp v;
    v.fn = NPU_V_QUANT_Q8; v.rows = M * Hq; v.cols = D;
    v.s0 = qsrc; v.rs0 = D * 4;
    v.d = q8_; v.dtD = NPU_DT_I8; v.rsD = D;
    v.s2 = qs_; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2;
    g.vec(v);
  }
  for (size_t b = 0; b < ss.size(); b++) {
    Seq &s = *ss[b];
    const uint64_t *tab = reinterpret_cast<const uint64_t *>(s.dn) + l * TAB;
    const int64_t r0 = (int64_t)b * T;
    const int rb = banked_ ? 0 : (int)b;  // > 6 sequences: this sequence's scalars LOADed into bank 0
    if (banked_) {
      const uint64_t *sc = reinterpret_cast<const uint64_t *>(s.dn) + c.L * TAB;
      for (int k = 0; k < 5; k++) g.loadr(sreg(0, k), sc + k);
    }
    const int rlen = sreg(rb, full ? R_LEN : R_WN);
    if (!w.shared) {
      g.label("attn.kv_write", l);
      g.loadr(P_KW, tab + 0); g.loadr(P_VW, tab + 2);
      if (o_.kv8) { g.loadr(P_KSW, tab + 1); g.loadr(P_VSW, tab + 3); }
      VecOp v;
      v.rows = T; v.cols = D; v.batch = kvh;
      v.s0 = ksrc + r0 * kvh * D; v.rs0 = kvh * D * 4; v.bs0 = D * 4;
      v.d = nullptr; v.rsD = kv_row(D); v.bsD = L * kv_row(D);
      VecOp u = v;
      u.s0 = vsrc_n + r0 * kvh * D;
      if (o_.kv8) {
        v.fn = kv_kquant(); v.dtD = kv_qdt();
        v.s2 = nullptr; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = L * D / 32 * 2;
        v.ind = {{10, P_KW}, {12, P_KSW}};
        u.fn = kv_vquant(); u.dtD = kv_qdt();
        u.s2 = nullptr; u.dt2 = NPU_DT_F16; u.rs2 = 2; u.cs2 = 1; u.bs2 = L * 2;
        u.ind = {{10, P_VW}, {12, P_VSW}};
      } else {
        v.fn = u.fn = NPU_V_COPY; v.dtD = u.dtD = kv_dt();
        v.ind = {{10, P_KW}};
        u.ind = {{10, P_VW}};
      }
      g.vec(v);
      g.vec(u);
    }
    if (grouped) {
      g.label("attn.q_quant", l);
      VecOp v;
      v.fn = NPU_V_QUANT_Q8; v.rows = T; v.cols = D; v.batch = Hq;
      v.s0 = qsrc + r0 * Hq * D; v.rs0 = Hq * D * 4; v.bs0 = D * 4;
      v.d = q8_ + r0 * Hq * D; v.dtD = NPU_DT_I8; v.rsD = D; v.bsD = T * D;
      v.s2 = qs_ + r0 * Hq * D / 32; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = T * D / 32 * 2;
      g.vec(v);
    }
    g.label("attn.qk", l);
    g.loadr(P_KR, tab + 4); g.loadr(P_VR, tab + 6);
    if (o_.kv8) { g.loadr(P_KSR, tab + 5); g.loadr(P_VSR, tab + 7); }
    // scores in fp16 (--attn-scores f16): with the int8 KV cache only the fused softmax + P' quantisers read them
    const bool s16 = o_.attn_s16 && o_.kv8;
    const int64_t ssb = s16 ? 2 : 4;
    const int sdt = s16 ? NPU_DT_F16 : NPU_DT_F32;
    auto Sp = [&](int64_t off) { return (const void *)((const char *)S_ + off * ssb); };
    GemmOp qk;
    qk.batch = Hq; qk.bdiv = G; qk.M = T; qk.N = 1; qk.K = D;
    qk.C = S_; qk.dtC = sdt; qk.ldc = L * ssb; qk.bsC = T * L * ssb;
    qk.alpha = 1.f;
    if (o_.kv8) {
      qk.A = q8_ + r0 * Hq * D; qk.dtA = NPU_DT_I8; qk.lda = Hq * D; qk.bsA = D;
      qk.SA = qs_ + r0 * Hq * D / 32; qk.ldsa = Hq * D / 32 * 2; qk.bsSA = D / 32 * 2;
      qk.dtB = kv_qdt(); qk.ldb = kv_row(D); qk.bsB = L * kv_row(D);
      qk.ldsb = D / 32 * 2; qk.bsSB = L * D / 32 * 2; qk.dtS = NPU_DT_F16;
      qk.ind = {{3, rlen}, {10, P_KR}, {12, P_KSR}};
      if (T == 1) {  // decode: the G query heads of a KV head are the M rows of one GEMM (K read once per KV head)
        qk.batch = kvh; qk.bdiv = 1; qk.M = G;
        qk.lda = D; qk.bsA = G * D;
        qk.ldsa = D / 32 * 2; qk.bsSA = G * D / 32 * 2;
        qk.ldc = L * ssb; qk.bsC = G * L * ssb;
      } else if (grouped) {  // rows (g, t) of a KV head; scores keep the [head][t][L] layout
        qk.batch = kvh; qk.bdiv = 1; qk.M = G * T;
        qk.lda = D; qk.bsA = G * T * D;
        qk.ldsa = D / 32 * 2; qk.bsSA = G * T * D / 32 * 2;
        qk.ldc = L * ssb; qk.bsC = G * T * L * ssb;
      }
    } else {
      qk.A = qn_ + r0 * Hq * D; qk.dtA = NPU_DT_F32; qk.lda = Hq * D * 4; qk.bsA = D * 4;
      qk.dtB = kv_dt(); qk.ldb = D * kv_bytes(); qk.bsB = L * D * kv_bytes();
      qk.ind = {{3, rlen}, {10, P_KR}};
    }
    g.gemm(qk);
    g.label("attn.softmax", l);
    const bool fused_pq = o_.kv8 && T == 1;  // decode: every cached key in range, P' quantisation fused
    if (fused_pq) {
      VecOp v;
      v.fn = NPU_V_SOFTMAX_PQ2_DEC; v.rows = G; v.cols = 1; v.batch = kvh;
      v.s0 = S_; v.dt0 = sdt; v.rs0 = L * ssb; v.bs0 = G * L * ssb;
      v.s1 = nullptr; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = L * 2;
      v.d = p8_; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = G * L;
      v.s2 = ps_; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = G * L / 32 * 4;
      v.imm0 = 1.f;
      v.ind = {{3, rlen}, {8, P_VSR}};
      g.vec(v);
    } else if (grouped) {
      for (int64_t h = 0; h < kvh; h++) {  // P_VSR steps through the KV heads' V scales (reloaded next layer)
        VecOp v;
        v.fn = full ? NPU_V_SOFTMAX_PQ2_CAUSAL : NPU_V_SOFTMAX_PQ2_WIN; v.rows = T; v.cols = 1; v.batch = G;
        v.s0 = Sp(h * G * T * L); v.dt0 = sdt; v.rs0 = L * ssb; v.bs0 = T * L * ssb;
        v.s1 = nullptr; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = 0;
        v.d = p8_ + h * G * T * L; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = T * L;
        v.s2 = ps_ + h * G * T * L / 32; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = T * L / 32 * 4;
        v.imm0 = 1.f;
        v.ind = {{3, rlen}, {8, P_VSR}};
        if (full) v.ind.push_back({24, sreg(rb, R_COFS)});
        else { v.ind.push_back({24, sreg(rb, R_WHI)}); v.ind.push_back({23, sreg(rb, R_WLO)}); }
        g.vec(v);
        if (h + 1 < kvh) g.addr(P_VSR, L * 2);
      }
    } else if (T == 1) {
      VecOp v;
      v.fn = NPU_V_SOFTMAX_DEC; v.rows = 1; v.cols = 1; v.batch = Hq;
      v.s0 = S_; v.rs0 = L * 4; v.bs0 = L * 4; v.d = S_; v.rsD = L * 4; v.bsD = L * 4;
      v.imm0 = 1.f;
      v.ind = {{3, rlen}};
      g.vec(v);
    } else {
      VecOp v;
      v.rows = T; v.cols = 1; v.batch = Hq;
      v.s0 = S_; v.rs0 = L * 4; v.bs0 = T * L * 4;
      v.d = S_; v.rsD = L * 4; v.bsD = T * L * 4;
      v.imm0 = 1.f;
      if (full) {
        v.fn = NPU_V_SOFTMAX; v.imm2 = -1.f;
        v.ind = {{3, rlen}};
        if (T > 1) v.ind.push_back({24, sreg(rb, R_COFS)});
      } else {
        v.fn = NPU_V_SOFTMAX_WIN;
        v.ind = {{3, rlen}, {24, sreg(rb, R_WHI)}, {23, sreg(rb, R_WLO)}};
      }
      g.vec(v);
    }
    g.label("attn.pv", l);
    GemmOp pv;
    pv.batch = Hq; pv.bdiv = G; pv.M = T; pv.N = D; pv.K = 1; pv.flags = NPU_GF_B_KN;
    pv.C = ao_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
    if (o_.kv8) {
      VecOp v;
      v.fn = NPU_V_QUANT_Q8_PRESCALE; v.rows = G * T; v.cols = 1; v.batch = kvh;
      v.s0 = S_; v.rs0 = L * 4; v.bs0 = G * T * L * 4;
      v.s1 = nullptr; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = L * 2;
      v.d = p8_; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = G * T * L;
      v.s2 = ps_; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = G * T * L / 32 * 4;
      v.ind = {{3, rlen}, {8, P_VSR}};
      if (!fused_pq && !grouped) g.vec(v);
      pv.A = p8_; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = T * L;
      pv.SA = ps_; pv.ldsa = L / 32 * 4; pv.bsSA = T * L / 32 * 4; pv.dtS = NPU_DT_F32;
      pv.dtB = kv_qdt(); pv.ldb = kv_row(D); pv.bsB = L * kv_row(D);
      if (T == 1) {  // decode: G query-head rows per KV head (V read once per KV head)
        pv.batch = kvh; pv.bdiv = 1; pv.M = G;
        pv.lda = L; pv.bsA = G * L;
        pv.ldsa = L / 32 * 4; pv.bsSA = G * L / 32 * 4;
        pv.ldc = D * 4; pv.bsC = G * D * 4;
      } else if (grouped) {  // rows (g, t) per KV head into [head][t][D], copied to [t][head] below
        pv.batch = kvh; pv.bdiv = 1; pv.M = G * T;
        pv.lda = L; pv.bsA = G * T * L;
        pv.ldsa = L / 32 * 4; pv.bsSA = G * T * L / 32 * 4;
        pv.C = aog_ + r0 * Hq * D; pv.ldc = D * 4; pv.bsC = G * T * D * 4;
      }
    } else {
      pv.A = S_; pv.dtA = NPU_DT_F32; pv.lda = L * 4; pv.bsA = T * L * 4;
      pv.dtB = kv_dt(); pv.ldb = D * kv_bytes(); pv.bsB = L * D * kv_bytes();
    }
    pv.ind = {{4, rlen}, {10, P_VR}};
    g.gemm(pv);
    if (grouped) {
      g.label("attn.pv_copy", l);
      VecOp cp;
      cp.fn = NPU_V_COPY; cp.rows = T; cp.cols = D; cp.batch = Hq;
      cp.s0 = aog_ + r0 * Hq * D; cp.rs0 = D * 4; cp.bs0 = T * D * 4;
      cp.d = ao_ + r0 * Hq * D; cp.rsD = Hq * D * 4; cp.bsD = D * 4;
      g.vec(cp);
    }
  }
  const float *osrc = ao_;
  if (o_.kv_rot) {  // rotate the attention output back: o = o'H
    g.label("attn.kv_rot", l);
    rot(ao_, M * Hq, ar_);
    osrc = ar_;
  }
  g.label("attn.o_proj", l);
  Act oa = act_of(osrc, Hq * D, Hq * D * 4);
  linear(g, w.o, M, oa, ot_, H * 4, false);
  g.label("attn.post_norm", l);
  post_add(w.post_attn);
  // ---- MLP (GeGLU-tanh)
  const int64_t I = w.down.K;
  g.label("mlp.norm", l);
  a = norm_act(g, h_, M, w.pre_ffw);
  g.label("mlp.gate_up", l);
  linear(g, w.gu, M, a, proj_, 2 * I * 4, false);
  g.label("mlp.act", l);
  Act ma;
  {
    VecOp v;
    v.rows = M; v.cols = 2 * I; v.s0 = proj_; v.rs0 = 2 * I * 4;
    if (qi) {
      v.fn = NPU_V_GEGLU_Q8; v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = I;
      v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = I / 32 * 2;
      ma.q = xq_; ma.s = xs_; ma.ldq = I; ma.lds = I / 32 * 2;
    } else {
      v.fn = NPU_V_GEGLU2; v.d = xf_; v.rsD = I * 4;
      ma.f = xf_; ma.ldf = I * 4;
    }
    g.vec(v);
  }
  g.label("mlp.down", l);
  linear(g, w.down, M, ma, ot_, H * 4, false);
  g.label("mlp.post_norm", l);
  post_add(w.post_ffw);
  // ---- per-layer embedding input
  if (c.ple) {
    const int64_t P = c.ple;
    g.label("ple.gate", l);
    Act ha = act_of(h_, H, H * 4);
    linear(g, w.ple_gate, M, ha, pg_, P * 4, false);
    VecOp v;
    v.fn = NPU_V_GEGLU; v.rows = M; v.cols = P;
    v.s0 = pg_; v.rs0 = P * 4;
    v.s1 = plp_ + l * P; v.rs1 = c.L * P * 4;
    v.d = pg_ + M * P; v.rsD = P * 4;
    g.vec(v);
    g.label("ple.proj", l);
    Act pa = act_of(pg_ + M * P, P, P * 4);
    linear(g, w.ple_proj, M, pa, ot_, H * 4, false);
    post_add(w.ple_norm);
  }
  if (c.scalar[(size_t)l] != 1.f) {
    g.label("layer_scalar", l);
    VecOp v;
    v.fn = NPU_V_AXPBY; v.rows = M; v.cols = H;
    v.s0 = h_; v.rs0 = H * 4; v.d = h_; v.rsD = H * 4;
    v.imm0 = c.scalar[(size_t)l]; v.imm1 = 0.f;
    g.vec(v);
  }
}

Graph &Gemma4::step_graph(const std::vector<int> &seq_ids, int T, int mode) {
  const int B = (int)seq_ids.size();
  int key_b = 0;
  const bool banked = seq_ids.size() > 6;
  if (banked) {
    for (size_t b = 1; b < seq_ids.size(); b++)
      if (seq_ids[b] != seq_ids[0] + (int)b) throw std::runtime_error("gemma4: > 6 sequences must be consecutive");
    key_b = -(seq_ids[0] * 256 + (int)seq_ids.size());
  } else
    for (int s : seq_ids) key_b = key_b * 8 + s + 1;
  StepKey key{key_b, T, mode};
  auto it = graphs_.find(key);
  if (it != graphs_.end()) return *it->second;
  if ((int64_t)B * T > Mmax_ || T > Tmax_) throw std::runtime_error("step graph larger than the scratch buffers");
  char name[64];
  snprintf(name, sizeof name, "gemma_step_B%d_T%d_m%d", B, T, mode);
  auto g = std::make_unique<Graph>(name);
  const int64_t M = (int64_t)B * T, H = c.H;
  std::vector<Seq *> ss;
  for (int s : seq_ids) ss.push_back(&seqs_[(size_t)s]);
  banked_ = banked;
  g->label("embed");
  if (embed_) g->gather(M, H * 2, embed_, tok_, emb_, H * 2, H * 2);
  else {  // the token's Q8 LM-head row and its block-32 scales, dequantised block by block (q x s, exact in f32)
    int8_t *q = reinterpret_cast<int8_t *>(emb_);
    uint16_t *sc = reinterpret_cast<uint16_t *>(q + M * H);
    g->gather(M, H, lm_head_.w, tok_, q, H, H);
    g->gather(M, H / 32 * 2, lm_head_.s, tok_, sc, H / 32 * 2, H / 32 * 2);
    VecOp v;
    v.fn = NPU_V_MUL; v.rows = M * H / 32; v.cols = 32;
    v.s0 = q; v.dt0 = NPU_DT_I8; v.rs0 = 32;
    v.s1 = sc; v.dt1 = NPU_DT_F16; v.rs1 = 2; v.cs1 = 0;
    v.d = embf_; v.rsD = 32 * 4;
    g->vec(v);
  }
  {
    VecOp v;
    v.fn = NPU_V_AXPBY; v.rows = M; v.cols = H;
    v.s0 = emb_; v.dt0 = NPU_DT_BF16; v.rs0 = H * 2;
    if (!embed_) { v.s0 = embf_; v.dt0 = NPU_DT_F32; v.rs0 = H * 4; }
    v.d = h_; v.rsD = H * 4;
    v.imm0 = (float)c.embed_scale; v.imm1 = 0.f;
    g->vec(v);
  }
  g->label("rope");
  g->gather(M, c.D * 4, rope_s_, posb_, cs_s_, c.D * 4, c.D * 4);
  g->gather(M, c.GD * 4, rope_f_, posb_, cs_f_, c.GD * 4, c.GD * 4);
  if (c.ple) {
    const int64_t P = c.ple, LP = c.L * c.ple;
    g->label("ple.inputs");
    Act a;
    if (ple_mproj_.is_int()) a = quant_act(*g, h_, H * 4, M, H);
    else { a.f = h_; a.ldf = H * 4; }
    linear(*g, ple_mproj_, M, a, plp_, LP * 4, false, 1.f / std::sqrt((float)H));
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = M * c.L; v.cols = P;
    v.s0 = plp_; v.rs0 = P * 4; v.s1 = ple_pnorm_; v.rs1 = 0;
    v.d = plp_; v.rsD = P * 4;
    v.imm0 = (float)c.eps; v.imm1 = 0.f; v.imm3 = 1.f / (float)P;
    g->vec(v);
    g->gather(M, LP * 2, ple_embed_, tok_, pe_, LP * 2, LP * 2);
    const float r2 = (float)std::sqrt(0.5);
    VecOp u;
    u.fn = NPU_V_SCALE_ADD; u.rows = M; u.cols = LP;
    u.s0 = plp_; u.rs0 = LP * 4;
    u.s1 = pe_; u.dt1 = NPU_DT_BF16; u.rs1 = LP * 2;
    u.d = plp_; u.rsD = LP * 4;
    u.imm0 = r2; u.imm1 = std::sqrt((float)P) * r2;
    g->vec(u);
  }
  for (int64_t l = 0; l < c.L; l++) emit_layer(*g, (int)l, M, T, ss);
  if (mode & 6) {
    g->label("final_norm", -1);
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = M; v.cols = H;
    v.s0 = h_; v.rs0 = H * 4; v.s1 = final_norm_; v.rs1 = 0;
    v.d = hf_; v.rsD = H * 4;
    v.imm0 = (float)c.eps; v.imm1 = 0.f; v.imm3 = 1.f / (float)H;
    if ((mode & 2) && !(mode & 4) && T > 1) { v.rows = B; v.s0 = h_ + (T - 1) * H; v.rs0 = T * H * 4; }
    g->vec(v);
    if (mode & 4) emit_head(*g, lm_head_, hf_, M, H * 4, amax_, logits_, (float)c.softcap);
    else emit_head(*g, lm_head_, hf_, B, H * 4, amax_, logits_, (float)c.softcap);
  }
  banked_ = false;
  g->finalize();
  Graph &ref = *g;
  graphs_[key] = std::move(g);
  return ref;
}

int Gemma4::prefill(int si, const std::vector<int32_t> &toks, std::vector<float> *logits, bool mtp) {
  if (mtp) throw std::runtime_error("gemma4 has no MTP head");
  Seq &s = seqs_[(size_t)si];
  const int n = (int)toks.size();
  if (s.pos + n > Lmax_) throw std::runtime_error("context overflow");
  if (logits) logits->assign((size_t)n * c.V, 0.f);
  int next = -1;
  for (int off = 0; off < n;) {
    const int T = std::min<int>(o_.prefill_chunk, n - off);
    const bool last = off + T == n;
    Graph &g = step_graph({si}, T, logits ? 4 : (last ? 2 : 0));
    for (int t = 0; t < T; t++) {
      tok_[t] = toks[(size_t)(off + t)];
      posb_[t] = s.pos + t;
    }
    set_regs(0, s, T);
    run(g);
    if (logits) memcpy(logits->data() + (size_t)off * c.V, logits_, (size_t)T * c.V * 4);
    next = logits ? amax_[T - 1] : amax_[0];
    s.pos += T;
    off += T;
  }
  s.hist.insert(s.hist.end(), toks.begin(), toks.end());
  return next;
}

std::vector<int32_t> Gemma4::decode(const std::vector<int> &sids, const std::vector<int32_t> &toks,
                                    std::vector<float> *logits) {
  const int B = (int)sids.size();
  Graph &g = step_graph(sids, 1, 2);
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    if (s.pos + 1 > Lmax_) throw std::runtime_error("context overflow");
    tok_[b] = toks[(size_t)b];
    posb_[b] = s.pos;
    set_regs(b, s, 1, B <= 6);
  }
  run(g);
  std::vector<int32_t> out(amax_, amax_ + B);
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    s.pos += 1;
    s.hist.push_back(toks[(size_t)b]);
  }
  if (logits) logits->assign(logits_, logits_ + (size_t)B * c.V);
  return out;
}

std::vector<int32_t> Gemma4::verify(int si, const std::vector<int32_t> &toks, std::vector<float> *logits) {
  Seq &s = seqs_[(size_t)si];
  const int T = (int)toks.size();
  if (s.pos + T > Lmax_) throw std::runtime_error("context overflow");
  Graph &g = step_graph({si}, T, 4);
  for (int t = 0; t < T; t++) {
    tok_[t] = toks[(size_t)t];
    posb_[t] = s.pos + t;
  }
  set_regs(0, s, T);
  run(g);
  if (logits) logits->assign(logits_, logits_ + (size_t)T * c.V);
  return std::vector<int32_t>(amax_, amax_ + T);
}

// attention-only model: rejected positions are simply overwritten later
void Gemma4::commit(int si, int n, int T) {
  (void)T;
  seqs_[(size_t)si].pos += n;
}

std::unique_ptr<Engine> make_gemma4(const NlModel &m, const EngineOpts &o) { return std::make_unique<Gemma4>(m, o); }

}  // namespace nl
