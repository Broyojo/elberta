// Qwen3.5 (hybrid Gated-DeltaNet + gated full attention) on the NPU.
//
// Every tensor operation is an NPU descriptor; the CPU only fills token /
// position buffers, sets P-registers and issues one npu.exec per step.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "engine.h"
#include "npu_rocc.h"
#include "npu_ucode_lib.h"

namespace nl {

const char *wfmt_name(WFmt f) {
  switch (f) {
  case WF_F32: return "f32";
  case WF_BF16: return "bf16";
  case WF_Q8: return "q8";
  case WF_Q4: return "q4";
  }
  return "?";
}

uint64_t Lin::bytes() const {
  uint64_t n = (uint64_t)(N * K);
  switch (fmt) {
  case WF_F32: return n * 4;
  case WF_BF16: return n * 2;
  case WF_Q8: return n + n / 32 * 2;
  case WF_Q4: return n / 2 + n / 32 * 2;
  }
  return 0;
}

static WFmt parse_fmt(const std::string &s) {
  if (s == "f32") return WF_F32;
  if (s == "bf16") return WF_BF16;
  if (s == "q8") return WF_Q8;
  if (s == "q4") return WF_Q4;
  throw std::runtime_error("bad weight dtype " + s);
}

static int npu_dt(WFmt f) {
  switch (f) {
  case WF_F32: return NPU_DT_F32;
  case WF_BF16: return NPU_DT_BF16;
  case WF_Q8: return NPU_DT_I8;
  case WF_Q4: return NPU_DT_I4;
  }
  return NPU_DT_F32;
}

Lin Qwen35::lin(const std::string &name) const {
  const NlTensor &t = m_.get(name);
  Lin l;
  l.w = t.data;
  l.s = t.scales;
  l.N = t.rows();
  l.K = t.cols();
  l.fmt = parse_fmt(t.dtype);
  return l;
}

const float *Qwen35::f32(const std::string &name) const {
  const NlTensor &t = m_.get(name);
  if (t.dtype != "f32") throw std::runtime_error(name + ": expected f32");
  return reinterpret_cast<const float *>(t.data);
}

uint64_t Qwen35::weight_bytes() const {
  uint64_t b = 0;
  for (auto &w : lw_) {
    b += w.gu.bytes() + w.down.bytes();
    b += w.a.qkv.bytes() + w.a.o.bytes() + w.d.in.bytes() + w.d.out.bytes();
  }
  return b + lm_head_.bytes();
}

// =================================================================== setup ==
Qwen35::Qwen35(const NlModel &m, const EngineOpts &o) : m_(m), o_(o) {
  const Json &j = m.config();
  if (j.gets("arch", "") != "qwen3_5") throw std::runtime_error("not a qwen3_5 model");
  c.H = j["hidden"].i64(); c.L = j["layers"].i64(); c.V = j["vocab"].i64(); c.I = j["inter"].i64();
  c.Hq = j["n_heads"].i64(); c.Hkv = j["n_kv"].i64(); c.D = j["head_dim"].i64(); c.rot = j["rot_dim"].i64();
  c.Hk = j["lin_k_heads"].i64(); c.Hv = j["lin_v_heads"].i64(); c.Dk = j["lin_dk"].i64(); c.Dv = j["lin_dv"].i64();
  c.C = 2 * c.Hk * c.Dk + c.Hv * c.Dv;
  c.theta = j["rope_theta"].num(); c.eps = j["rms_eps"].num();
  c.tie = j["tie"].boolean(); c.has_mtp = j["mtp"].boolean();
  for (auto &e : j["eos"].a) c.eos.push_back((int)e.i64());
  for (auto &t : j["layer_types"].a) {
    bool f = t.str() == "full";
    c.sub.push_back(f ? c.n_attn++ : c.n_dn++);
    c.is_full.push_back(f);
  }
  if (c.Dk + 1 > NPU_VCHUNK) throw std::runtime_error("gdn_step needs Dk+1 <= 256");
  if (c.Hv % c.Hk) throw std::runtime_error("Hv must be a multiple of Hk");
  if (o_.mtp && !c.has_mtp) throw std::runtime_error("model has no MTP head");
  if (o_.max_seqs > 7) throw std::runtime_error("at most 7 sequences (P-register budget)");
  if (o_.mtp && o_.max_seqs > 6) throw std::runtime_error("MTP: at most 6 sequences");

  // ---- weights
  lw_.resize((size_t)c.L);
  for (int64_t i = 0; i < c.L; i++) {
    std::string p = "l" + std::to_string(i);
    LayerW &w = lw_[(size_t)i];
    w.in_norm = f32(p + ".in_norm"); w.post_norm = f32(p + ".post_norm");
    w.gu = lin(p + ".gate_up"); w.down = lin(p + ".down");
    if (c.is_full[(size_t)i]) {
      w.a.qkv = lin(p + ".qkv"); w.a.o = lin(p + ".o_proj");
      w.a.qn = f32(p + ".q_norm"); w.a.kn = f32(p + ".k_norm");
    } else {
      w.d.in = lin(p + ".in_proj"); w.d.out = lin(p + ".out_proj");
      w.d.convw = f32(p + ".conv_w"); w.d.gate = f32(p + ".gate_c"); w.d.gnorm = f32(p + ".gnorm");
    }
  }
  wfmt = lw_[0].gu.fmt;
  lm_head_ = lin("lm_head");
  final_norm_ = f32("final_norm");
  const NlTensor &et = m.get("embed");
  embed_ = et.data;
  embed_dt_ = et.dtype == "f32" ? NPU_DT_F32 : NPU_DT_BF16;
  if (o_.mtp) {
    mtp_enorm_ = f32("mtp.e_norm"); mtp_hnorm_ = f32("mtp.h_norm"); mtp_norm_ = f32("mtp.norm");
    mtp_fc_ = lin("mtp.fc");
    LayerW &w = mtpw_;
    w.in_norm = f32("mtp.l0.in_norm"); w.post_norm = f32("mtp.l0.post_norm");
    w.gu = lin("mtp.l0.gate_up"); w.down = lin("mtp.l0.down");
    w.a.qkv = lin("mtp.l0.qkv"); w.a.o = lin("mtp.l0.o_proj");
    w.a.qn = f32("mtp.l0.q_norm"); w.a.kn = f32("mtp.l0.k_norm");
  }

  // ---- scratch
  const int64_t H = c.H, D = c.D;
  Tmax_ = std::max<int64_t>(o_.prefill_chunk, o_.max_draft + 1);
  Mmax_ = std::max<int64_t>(Tmax_, (int64_t)o_.max_seqs * (o_.max_draft + 1));
  Lmax_ = (o_.max_ctx + 31) / 32 * 32;
  const int64_t Wq = c.Hq * 2 * D + 2 * c.Hkv * D, Wdn = c.C + c.Hv * c.Dv + 2 * c.Hv;
  Pmax_ = std::max({Wq, Wdn, 2 * c.I});
  Kmax_ = std::max({H, c.Hv * c.Dv, c.Hq * D, c.I, 2 * H});
  const int64_t M = Mmax_;
  h_ = arena_.alloc_t<float>((size_t)(M * H));
  emb_ = arena_.alloc_t<uint16_t>((size_t)(M * H));
  ef_ = arena_.alloc_t<float>((size_t)(M * H));
  xq_ = arena_.alloc_t<int8_t>((size_t)(M * Kmax_));
  xs_ = arena_.alloc_t<uint16_t>((size_t)(M * Kmax_ / 32 + 64));
  xf_ = arena_.alloc_t<float>((size_t)(M * Kmax_));
  proj_ = arena_.alloc_t<float>((size_t)(M * Pmax_));
  conv_ = arena_.alloc_t<float>((size_t)(M * c.C));
  pack_ = arena_.alloc_t<float>((size_t)(M * c.Hv * 2 * (c.Dk + 1)));
  qn_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
  kn_ = arena_.alloc_t<float>((size_t)(M * c.Hkv * D));
  q8_ = arena_.alloc_t<int8_t>((size_t)(M * c.Hq * D));
  qs_ = arena_.alloc_t<uint16_t>((size_t)(M * c.Hq * D / 32));
  ao_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
  go_ = arena_.alloc_t<float>((size_t)(M * c.Hv * c.Dv));
  hf_ = arena_.alloc_t<float>((size_t)(M * H));
  S_ = arena_.alloc_t<float>((size_t)(c.Hq * Tmax_ * Lmax_));
  p8_ = arena_.alloc_t<int8_t>((size_t)(c.Hq * Tmax_ * Lmax_));
  ps_ = arena_.alloc_t<uint16_t>((size_t)(c.Hq * Tmax_ * Lmax_ / 32));
  cs_ = arena_.alloc_t<float>((size_t)(M * c.rot));
  logit_rows_ = M;
  logits_ = arena_.alloc_t<float>((size_t)(logit_rows_ * c.V));
  tok_ = arena_.alloc_t<int32_t>((size_t)M);
  posb_ = arena_.alloc_t<int32_t>((size_t)M);
  amax_ = arena_.alloc_t<int32_t>((size_t)M);
  if (o_.mtp) {
    mh_ = arena_.alloc_t<float>((size_t)(M * H));
    mhid_ = arena_.alloc_t<float>((size_t)(M * H));
    msel_h_ = arena_.alloc_t<float>((size_t)H);
    vtok_ = arena_.alloc_t<int32_t>((size_t)M);
    mtok_ = arena_.alloc_t<int32_t>((size_t)M);
    mpos_ = arena_.alloc_t<int32_t>((size_t)M);
    msel_ = arena_.alloc_t<int32_t>(16);
    mamax_ = arena_.alloc_t<int32_t>(64);
  }
  // RoPE table [Lmax][rot]: cos | sin of fp32(pos * inv_freq_f32) (as HF computes it)
  rope_ = arena_.alloc_t<float>((size_t)(Lmax_ * c.rot));
  const int64_t half = c.rot / 2;
  for (int64_t p = 0; p < Lmax_; p++)
    for (int64_t i = 0; i < half; i++) {
      float inv = (float)(1.0 / std::pow(c.theta, (double)(2 * i) / (double)c.rot));
      float ang = (float)p * inv;
      rope_[p * c.rot + i] = (float)std::cos((double)ang);
      rope_[p * c.rot + half + i] = (float)std::sin((double)ang);
    }

  // ---- per-sequence state
  n_slots_ = std::max(1, o_.max_draft + 1);
  const int64_t kvb = o_.kv8 ? 1 : 2;
  k_layer_ = c.Hkv * Lmax_ * D * kvb;
  v_layer_ = k_layer_;
  ks_layer_ = o_.kv8 ? c.Hkv * Lmax_ * D / 32 * 2 : 0;
  vs_layer_ = o_.kv8 ? c.Hkv * Lmax_ * 2 : 0;
  dn_layer_ = c.Hv * c.Dv * (c.Dk + 1) * 4;
  dn_slot_ = dn_layer_ * c.n_dn;
  win_layer_ = (3 + Tmax_) * c.C * 4;
  seqs_.resize((size_t)o_.max_seqs);
  for (auto &s : seqs_) alloc_seq(s);
}

Qwen35::~Qwen35() = default;

void Qwen35::alloc_seq(Seq &s) {
  s.k = arena_.alloc((size_t)(k_layer_ * c.n_attn));
  s.v = arena_.alloc((size_t)(v_layer_ * c.n_attn));
  if (o_.kv8) {
    s.ks = arena_.alloc((size_t)(ks_layer_ * c.n_attn));
    s.vs = arena_.alloc((size_t)(vs_layer_ * c.n_attn));
  }
  s.dn = static_cast<float *>(arena_.alloc((size_t)(dn_slot_ * n_slots_)));
  s.win = static_cast<float *>(arena_.alloc((size_t)(win_layer_ * c.n_dn)));
  if (o_.mtp) {
    s.mk = arena_.alloc((size_t)k_layer_);
    s.mv = arena_.alloc((size_t)v_layer_);
    if (o_.kv8) {
      s.mks = arena_.alloc((size_t)ks_layer_);
      s.mvs = arena_.alloc((size_t)vs_layer_);
    }
  }
}

void Qwen35::reset(int si) {
  Seq &s = seqs_[(size_t)si];
  s.pos = s.shift = s.slot = s.mtp_pos = 0;
  s.hist.clear();
  memset(s.dn, 0, (size_t)(dn_slot_ * n_slots_));
  memset(s.win, 0, (size_t)(win_layer_ * c.n_dn));
}

// ============================================================ primitives ===
static inline const char *cp(const void *p, int64_t off) { return static_cast<const char *>(p) + off; }
static inline char *mp(void *p, int64_t off) { return static_cast<char *>(p) + off; }

void Qwen35::emit_embed(Graph &g, int64_t M, const int32_t *tok, float *dst) {
  const int64_t H = c.H;
  g.label("embed");
  if (embed_dt_ == NPU_DT_F32) {
    g.gather(M, H * 4, embed_, tok, dst, H * 4, H * 4);
    return;
  }
  g.gather(M, H * 2, embed_, tok, emb_, H * 2, H * 2);
  VecOp v;
  v.fn = NPU_V_COPY; v.rows = M; v.cols = H;
  v.s0 = emb_; v.dt0 = NPU_DT_BF16; v.rs0 = H * 2;
  v.d = dst; v.dtD = NPU_DT_F32; v.rsD = H * 4;
  g.vec(v);
}

// RMSNorm (zero-centred weight: x * rsqrt(mean x^2 + eps) * (1 + w)) of M rows of
// src into the activation buffers; int8+scales when want_int, else f32.
Act Qwen35::norm_act(Graph &g, const float *src, int64_t ld_src, int64_t M, const float *w, bool want_int) {
  const int64_t H = c.H;
  VecOp v;
  v.rows = M; v.cols = H;
  v.s0 = src; v.rs0 = ld_src;
  v.s1 = w; v.rs1 = 0;
  v.imm0 = (float)c.eps; v.imm1 = 1.f; v.imm3 = 1.f / (float)H;
  Act a;
  if (want_int) {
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

void Qwen35::linear(Graph &g, const Lin &W, int64_t M, const Act &a, float *out, int64_t ldc, bool accum) {
  GemmOp op;
  op.M = M; op.N = W.N; op.K = W.K;
  op.B = W.w; op.dtB = npu_dt(W.fmt);
  op.C = out; op.dtC = NPU_DT_F32; op.ldc = M > 1 ? ldc : 0;
  if (accum) { op.flags |= NPU_GF_ACCUM; op.beta = 1.f; }
  if (W.is_int()) {
    if (!a.q) throw std::runtime_error("linear: int weights need int8 activations");
    op.A = a.q; op.dtA = NPU_DT_I8; op.lda = M > 1 ? a.ldq : 0;
    op.SA = a.s; op.ldsa = M > 1 ? a.lds : 0;
    op.ldb = W.fmt == WF_Q4 ? W.K / 2 : W.K;
    op.SB = W.s; op.ldsb = W.K / 32 * 2; op.dtS = NPU_DT_F16;
  } else {
    if (!a.f) throw std::runtime_error("linear: fp weights need f32 activations");
    op.A = a.f; op.dtA = NPU_DT_F32; op.lda = M > 1 ? a.ldf : 0;
    op.ldb = W.K * (W.fmt == WF_BF16 ? 2 : 4);
  }
  g.gemm(op);
}

// ---------------------------------------------------------- attention -----
// regs[b] = {len, cofs, kw, ksw, vw, vsw}; cache bases come from ss[b] (+ aidx
// layer offset), or the MTP cache when aidx < 0.
void Qwen35::emit_attn(Graph &g, const LayerW &w, int aidx, float *res, int64_t M, int T, const std::vector<Seq *> &ss,
                       const std::vector<std::array<int, 6>> &regs, bool causal) {
  const int64_t H = c.H, D = c.D, Hq = c.Hq, Hkv = c.Hkv, G = Hq / Hkv, L = Lmax_;
  const int64_t Wq = w.a.qkv.N;
  const bool qi = w.a.qkv.is_int();
  const int layer = g.layer();
  std::string P = aidx >= 0 ? "attn." : "mtp.attn.";
  g.label(P + "norm", layer);
  Act a = norm_act(g, res, H * 4, M, w.in_norm, qi);
  g.label(P + "qkv", layer);
  linear(g, w.a.qkv, M, a, proj_, Wq * 4, false);
  // q / k RMSNorm (+1 weights), per head, then partial RoPE in place
  g.label(P + "qk_norm", layer);
  {
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = Hq; v.cols = D; v.batch = M;
    v.s0 = proj_; v.rs0 = 2 * D * 4; v.bs0 = Wq * 4;
    v.s1 = w.a.qn; v.rs1 = 0;
    v.d = qn_; v.rsD = D * 4; v.bsD = Hq * D * 4;
    v.imm0 = (float)c.eps; v.imm1 = 1.f; v.imm3 = 1.f / (float)D;
    g.vec(v);
    v.rows = Hkv; v.s0 = proj_ + Hq * 2 * D; v.rs0 = D * 4;
    v.s1 = w.a.kn; v.d = kn_; v.bsD = Hkv * D * 4;
    g.vec(v);
  }
  g.label(P + "rope", layer);
  for (int which = 0; which < 2; which++) {
    VecOp v;
    v.fn = NPU_V_ROPE; v.rows = which ? Hkv : Hq; v.cols = c.rot; v.batch = M;
    float *x = which ? kn_ : qn_;
    v.s0 = x; v.rs0 = D * 4; v.bs0 = (which ? Hkv : Hq) * D * 4;
    v.d = x; v.rsD = v.rs0; v.bsD = v.bs0;
    v.s1 = cs_; v.rs1 = 0; v.bs1 = c.rot * 4;
    v.s2 = cs_ + c.rot / 2; v.rs2 = 0; v.bs2 = c.rot * 4;
    g.vec(v);
  }
  const float scale = 1.f / std::sqrt((float)D);
  if (o_.kv8) {
    g.label(P + "q_quant", layer);
    {
      VecOp v;
      v.fn = NPU_V_QUANT_Q8; v.rows = M * Hq; v.cols = D;
      v.s0 = qn_; v.rs0 = D * 4;
      v.d = q8_; v.dtD = NPU_DT_I8; v.rsD = D;
      v.s2 = qs_; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2;
      g.vec(v);
    }
  }
  for (size_t b = 0; b < ss.size(); b++) {
    Seq &s = *ss[b];
    const auto &R = regs[b];
    const int64_t r0 = (int64_t)b * T;
    void *kc = aidx >= 0 ? mp(s.k, aidx * k_layer_) : s.mk;
    void *vc = aidx >= 0 ? mp(s.v, aidx * v_layer_) : s.mv;
    void *ksc = aidx >= 0 ? mp(s.ks, aidx * ks_layer_) : s.mks;
    void *vsc = aidx >= 0 ? mp(s.vs, aidx * vs_layer_) : s.mvs;
    if (o_.kv8) {
      g.label(P + "kv_write", layer);
      VecOp v;  // K: int8 + fp16 block-32 scales along head_dim
      v.fn = NPU_V_QUANT_Q8; v.rows = T; v.cols = D; v.batch = Hkv;
      v.s0 = kn_ + r0 * Hkv * D; v.rs0 = Hkv * D * 4; v.bs0 = D * 4;
      v.d = kc; v.dtD = NPU_DT_I8; v.rsD = D; v.bsD = L * D;
      v.s2 = ksc; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = L * D / 32 * 2;
      v.ind = {{10, R[2]}, {12, R[3]}};
      g.vec(v);
      VecOp u;  // V: int8 + one fp16 scale per token and head
      u.fn = NPU_V_QUANT_Q8_ROW; u.rows = T; u.cols = D; u.batch = Hkv;
      u.s0 = proj_ + r0 * Wq + Hq * 2 * D + Hkv * D; u.rs0 = Wq * 4; u.bs0 = D * 4;
      u.d = vc; u.dtD = NPU_DT_I8; u.rsD = D; u.bsD = L * D;
      u.s2 = vsc; u.dt2 = NPU_DT_F16; u.rs2 = 2; u.cs2 = 1; u.bs2 = L * 2;
      u.ind = {{10, R[4]}, {12, R[5]}};
      g.vec(u);
      g.label(P + "qk", layer);
      GemmOp qk;
      qk.batch = Hq; qk.bdiv = G; qk.M = T; qk.N = 1; qk.K = D;
      qk.A = q8_ + r0 * Hq * D; qk.dtA = NPU_DT_I8; qk.lda = Hq * D; qk.bsA = D;
      qk.SA = qs_ + r0 * Hq * D / 32; qk.ldsa = Hq * D / 32 * 2; qk.bsSA = D / 32 * 2;
      qk.B = kc; qk.dtB = NPU_DT_I8; qk.ldb = D; qk.bsB = L * D;
      qk.SB = ksc; qk.ldsb = D / 32 * 2; qk.bsSB = L * D / 32 * 2; qk.dtS = NPU_DT_F16;
      qk.C = S_; qk.dtC = NPU_DT_F32; qk.ldc = L * 4; qk.bsC = T * L * 4;
      qk.alpha = scale;
      qk.ind = {{3, R[0]}};
      g.gemm(qk);
    } else {
      g.label(P + "kv_write", layer);
      VecOp v;
      v.fn = NPU_V_COPY; v.rows = T; v.cols = D; v.batch = Hkv;
      v.s0 = kn_ + r0 * Hkv * D; v.rs0 = Hkv * D * 4; v.bs0 = D * 4;
      v.d = kc; v.dtD = NPU_DT_BF16; v.rsD = D * 2; v.bsD = L * D * 2;
      v.ind = {{10, R[2]}};
      g.vec(v);
      v.s0 = proj_ + r0 * Wq + Hq * 2 * D + Hkv * D; v.rs0 = Wq * 4;
      v.d = vc; v.ind = {{10, R[4]}};
      g.vec(v);
      g.label(P + "qk", layer);
      GemmOp qk;
      qk.batch = Hq; qk.bdiv = G; qk.M = T; qk.N = 1; qk.K = D;
      qk.A = qn_ + r0 * Hq * D; qk.dtA = NPU_DT_F32; qk.lda = Hq * D * 4; qk.bsA = D * 4;
      qk.B = kc; qk.dtB = NPU_DT_BF16; qk.ldb = D * 2; qk.bsB = L * D * 2;
      qk.C = S_; qk.dtC = NPU_DT_F32; qk.ldc = L * 4; qk.bsC = T * L * 4;
      qk.alpha = scale;
      qk.ind = {{3, R[0]}};
      g.gemm(qk);
    }
    g.label(P + "softmax", layer);
    {
      VecOp v;
      v.fn = NPU_V_SOFTMAX; v.rows = T; v.cols = 1; v.batch = Hq;
      v.s0 = S_; v.rs0 = L * 4; v.bs0 = T * L * 4;
      v.d = S_; v.rsD = L * 4; v.bsD = T * L * 4;
      v.imm0 = 1.f; v.imm2 = -1.f;
      v.ind = {{3, R[0]}};
      if (causal && T > 1) v.ind.push_back({24, R[1]});
      g.vec(v);
    }
    g.label(P + "pv", layer);
    if (o_.kv8) {
      VecOp v;  // P' = P * v_scale[token], quantised in blocks of 32 tokens
      v.fn = NPU_V_QUANT_Q8_PRESCALE; v.rows = G * T; v.cols = 1; v.batch = Hkv;
      v.s0 = S_; v.rs0 = L * 4; v.bs0 = G * T * L * 4;
      v.s1 = vsc; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = L * 2;
      v.d = p8_; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = G * T * L;
      v.s2 = ps_; v.dt2 = NPU_DT_F16; v.rs2 = L / 32 * 2; v.bs2 = G * T * L / 32 * 2;
      v.ind = {{3, R[0]}};
      g.vec(v);
      GemmOp pv;
      pv.batch = Hq; pv.bdiv = G; pv.M = T; pv.N = D; pv.K = 1;
      pv.A = p8_; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = T * L;
      pv.SA = ps_; pv.ldsa = L / 32 * 2; pv.bsSA = T * L / 32 * 2; pv.dtS = NPU_DT_F16;
      pv.B = vc; pv.dtB = NPU_DT_I8; pv.ldb = D; pv.bsB = L * D; pv.flags = NPU_GF_B_KN;
      pv.C = ao_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
      pv.ind = {{4, R[0]}};
      g.gemm(pv);
    } else {
      GemmOp pv;
      pv.batch = Hq; pv.bdiv = G; pv.M = T; pv.N = D; pv.K = 1;
      pv.A = S_; pv.dtA = NPU_DT_F32; pv.lda = L * 4; pv.bsA = T * L * 4;
      pv.B = vc; pv.dtB = NPU_DT_BF16; pv.ldb = D * 2; pv.bsB = L * D * 2; pv.flags = NPU_GF_B_KN;
      pv.C = ao_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
      pv.ind = {{4, R[0]}};
      g.gemm(pv);
    }
    if (aidx >= 0) {  // advance this sequence's cache write pointers to the next attention layer
      g.label(P + "regs", layer);
      g.addr(R[2], k_layer_);
      g.addr(R[4], v_layer_);
      if (o_.kv8) {
        g.addr(R[3], ks_layer_);
        g.addr(R[5], vs_layer_);
      }
    }
  }
  // output gate: o * sigmoid(gate), then o_proj (+ residual via GEMM accumulate)
  g.label(P + "gate", layer);
  Act ga;
  {
    VecOp v;
    v.rows = Hq; v.cols = D; v.batch = M;
    v.s0 = ao_; v.rs0 = D * 4; v.bs0 = Hq * D * 4;
    v.s1 = proj_ + D; v.rs1 = 2 * D * 4; v.bs1 = Wq * 4;
    if (w.a.o.is_int()) {
      v.fn = NPU_V_SIGMUL_Q8;
      v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = D; v.bsD = Hq * D;
      v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = Hq * D / 32 * 2;
      ga.q = xq_; ga.s = xs_; ga.ldq = Hq * D; ga.lds = Hq * D / 32 * 2;
    } else {
      v.fn = NPU_V_SIGMUL;
      v.d = xf_; v.rsD = D * 4; v.bsD = Hq * D * 4;
      ga.f = xf_; ga.ldf = Hq * D * 4;
    }
    g.vec(v);
  }
  g.label(P + "o_proj", layer);
  linear(g, w.a.o, M, ga, res, H * 4, true);
}

// ------------------------------------------------------- gated DeltaNet ----
void Qwen35::emit_dn(Graph &g, const LayerW &w, int di, int64_t M, int T, const std::vector<Seq *> &ss,
                     const std::vector<int> &st_regs, bool inplace) {
  const int64_t H = c.H, C = c.C, Hk = c.Hk, Hv = c.Hv, Dk = c.Dk, Dv = c.Dv, vd = Hv * Dv;
  const int64_t Wdn = w.d.in.N, pk = 2 * (Dk + 1), rep = Hv / Hk;
  const bool qi = w.d.in.is_int();
  const int layer = g.layer();
  g.label("dn.norm", layer);
  Act a = norm_act(g, h_, H * 4, M, w.in_norm, qi);
  g.label("dn.in_proj", layer);
  linear(g, w.d.in, M, a, proj_, Wdn * 4, false);
  // causal depthwise conv (kernel 4) over [3 state rows | T new rows] + SiLU
  g.label("dn.conv", layer);
  for (size_t b = 0; b < ss.size(); b++) {
    float *win = ss[b]->win + di * win_layer_ / 4;
    float *out = conv_ + (int64_t)b * T * C;
    g.copy2d(T, C * 4, proj_ + (int64_t)b * T * Wdn, win + 3 * C, Wdn * 4, C * 4);
    VecOp v;
    v.fn = NPU_V_CONV2; v.rows = T; v.cols = 2 * C;
    v.s0 = win; v.rs0 = C * 4;
    v.s1 = w.d.convw; v.rs1 = 0;
    v.d = out; v.rsD = C * 4;
    g.vec(v);
    v.fn = NPU_V_CONV2_SILU;
    v.s0 = win + 2 * C; v.s1 = w.d.convw + 2 * C;
    v.s2 = out; v.rs2 = C * 4;
    g.vec(v);
  }
  // pack per (token, v-head): [g | k (l2-normed) | beta | q (l2-normed)]
  g.label("dn.qk_l2norm", layer);
  for (int which = 0; which < 2; which++)
    for (int64_t r = 0; r < rep; r++) {
      VecOp v;
      v.fn = NPU_V_L2NORM; v.rows = Hk; v.cols = Dk; v.batch = M;
      v.s0 = conv_ + (which ? Hk * Dk : 0); v.rs0 = Dk * 4; v.bs0 = C * 4;
      v.d = pack_ + r * pk + (which ? 1 : Dk + 2); v.rsD = rep * pk * 4; v.bsD = Hv * pk * 4;
      v.imm0 = 1e-6f;
      g.vec(v);
    }
  g.label("dn.gates", layer);
  {
    VecOp v;
    v.fn = NPU_V_GDN_GATE; v.rows = Hv; v.cols = 2 * Hv; v.batch = M;
    v.s0 = proj_ + C + vd; v.rs0 = 4; v.bs0 = Wdn * 4;
    v.s1 = w.d.gate; v.rs1 = 4; v.bs1 = 0;
    v.d = pack_; v.rsD = pk * 4; v.bsD = Hv * pk * 4;
    v.s2 = pack_ + Dk + 1; v.rs2 = pk * 4; v.bs2 = Hv * pk * 4;
    g.vec(v);
  }
  // recurrence: one fused descriptor per (sequence, token); o overwrites v in conv_
  g.label("dn.recur", layer);
  for (size_t b = 0; b < ss.size(); b++) {
    Seq &s = *ss[b];
    auto slot_addr = [&](int j) { return (float *)mp(s.dn, j * dn_slot_ + di * dn_layer_); };
    for (int t = 0; t < T; t++) {
      const int64_t m = (int64_t)b * T + t;
      VecOp v;
      v.fn = NPU_V_GDN_STEP; v.rows = Dv; v.cols = pk; v.batch = Hv;
      v.s0 = t == 0 ? slot_addr(0) : slot_addr(inplace ? 0 : t - 1);
      v.rs0 = (Dk + 1) * 4; v.bs0 = Dv * (Dk + 1) * 4;
      v.d = slot_addr(inplace ? 0 : t); v.rsD = v.rs0; v.bsD = v.bs0;
      v.s1 = pack_ + m * Hv * pk; v.rs1 = 0; v.bs1 = pk * 4;
      v.s2 = conv_ + m * C + 2 * Hk * Dk; v.rs2 = 4; v.cs2 = 0; v.bs2 = Dv * 4;
      v.imm0 = 1.f / std::sqrt((float)Dk);
      if (t == 0) v.ind = {{6, st_regs[b]}};
      g.vec(v);
    }
    g.label("dn.regs", layer);
    g.addr(st_regs[b], dn_layer_);
    g.label("dn.recur", layer);
  }
  g.label("dn.out_norm", layer);
  {
    VecOp v;
    v.fn = NPU_V_RMSNORM_GATED; v.rows = Hv; v.cols = Dv; v.batch = M;
    v.s0 = conv_ + 2 * Hk * Dk; v.rs0 = Dv * 4; v.bs0 = C * 4;
    v.s1 = proj_ + C; v.rs1 = Dv * 4; v.bs1 = Wdn * 4;
    v.s2 = w.d.gnorm; v.rs2 = 0; v.bs2 = 0;
    v.d = go_; v.rsD = Dv * 4; v.bsD = vd * 4;
    v.imm0 = (float)c.eps; v.imm3 = 1.f / (float)Dv;
    g.vec(v);
  }
  Act oa;
  if (w.d.out.is_int()) {
    VecOp v;
    v.fn = NPU_V_QUANT_Q8; v.rows = M; v.cols = vd;
    v.s0 = go_; v.rs0 = vd * 4;
    v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = vd;
    v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = vd / 32 * 2;
    g.vec(v);
    oa.q = xq_; oa.s = xs_; oa.ldq = vd; oa.lds = vd / 32 * 2;
  } else {
    oa.f = go_; oa.ldf = vd * 4;
  }
  g.label("dn.out_proj", layer);
  linear(g, w.d.out, M, oa, h_, H * 4, true);
}

// ------------------------------------------------------------------ MLP ----
void Qwen35::emit_mlp(Graph &g, const LayerW &w, float *res, int64_t M) {
  const int64_t H = c.H, I = w.down.K;
  const bool qi = w.gu.is_int();
  const int layer = g.layer();
  g.label("mlp.norm", layer);
  Act a = norm_act(g, res, H * 4, M, w.post_norm, qi);
  g.label("mlp.gate_up", layer);
  linear(g, w.gu, M, a, proj_, 2 * I * 4, false);
  g.label("mlp.act", layer);
  Act ma;
  VecOp v;
  v.rows = M; v.cols = 2 * I;
  v.s0 = proj_; v.rs0 = 2 * I * 4;
  if (w.down.is_int()) {
    v.fn = NPU_V_SWIGLU_Q8;
    v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = I;
    v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = I / 32 * 2;
    ma.q = xq_; ma.s = xs_; ma.ldq = I; ma.lds = I / 32 * 2;
  } else {
    v.fn = NPU_V_SWIGLU2;
    v.d = xf_; v.rsD = I * 4;
    ma.f = xf_; ma.ldf = I * 4;
  }
  g.vec(v);
  g.label("mlp.down", layer);
  linear(g, w.down, M, ma, res, H * 4, true);
}

// LM head + greedy argmax over `nrows` rows of already-normalised f32 hidden
// states hsrc (row stride ld_rows bytes).
void Qwen35::emit_head(Graph &g, const float *hsrc, int64_t nrows, int64_t ld_rows, int32_t *amax_out,
                       float *logits_out) {
  const int64_t H = c.H, V = c.V;
  g.label("lm_head", -1);
  Act a;
  if (lm_head_.is_int()) {
    VecOp v;
    v.fn = NPU_V_QUANT_Q8; v.rows = nrows; v.cols = H;
    v.s0 = hsrc; v.rs0 = ld_rows;
    v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = H;
    v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = H / 32 * 2;
    g.vec(v);
    a.q = xq_; a.s = xs_; a.ldq = H; a.lds = H / 32 * 2;
  } else {
    a.f = hsrc; a.ldf = ld_rows;
  }
  linear(g, lm_head_, nrows, a, logits_out, V * 4, false);
  g.label("argmax", -1);
  VecOp v;
  v.fn = NPU_V_RARGMAX; v.rows = nrows; v.cols = V;
  v.s0 = logits_out; v.rs0 = V * 4;
  v.d = amax_out; v.dtD = NPU_DT_I32; v.rsD = 4;
  g.vec(v);
}

// ================================================================ graphs ===
// mode bits: 1 inplace DeltaNet (prefill / plain decode), 2 logits of the last
// row per sequence, 4 logits of all rows, 8 keep final hidden (all rows, MTP)
Graph &Qwen35::step_graph(const std::vector<int> &seq_ids, int T, int mode) {
  const int B = (int)seq_ids.size();
  int key_b = 0;
  for (int s : seq_ids) key_b = key_b * 8 + s + 1;
  StepKey key{key_b, T, mode};
  auto it = graphs_.find(key);
  if (it != graphs_.end()) return *it->second;
  if ((int64_t)B * T > Mmax_ || T > Tmax_) throw std::runtime_error("step graph larger than the scratch buffers");
  const bool inplace = mode & 1;
  if (!inplace && T > n_slots_) throw std::runtime_error("verify T exceeds DeltaNet state slots");
  char name[64];
  snprintf(name, sizeof name, "step_B%d_T%d_m%d", B, T, mode);
  auto g = std::make_unique<Graph>(name);
  const int64_t M = (int64_t)B * T, H = c.H;
  std::vector<Seq *> ss;
  std::vector<std::array<int, 6>> regs;
  std::vector<int> st;
  for (int b = 0; b < B; b++) {
    ss.push_back(&seqs_[(size_t)seq_ids[(size_t)b]]);
    regs.push_back({preg::seq(b, preg::LEN), preg::seq(b, preg::COFS), preg::seq(b, preg::KW),
                    preg::seq(b, preg::KSW), preg::seq(b, preg::VW), preg::seq(b, preg::VSW)});
    st.push_back(preg::seq(b, preg::ST));
  }
  emit_embed(*g, M, tok_, h_);
  g->label("rope");
  g->gather(M, c.rot * 4, rope_, posb_, cs_, c.rot * 4, c.rot * 4);
  g->label("dn.conv_shift");
  for (int b = 0; b < B; b++)  // conv state = last 3 rows of the previous window (src offset in a P-register)
    g->copy2d(c.n_dn, 3 * c.C * 4, nullptr, ss[(size_t)b]->win, win_layer_, win_layer_,
              {{6, preg::seq(b, preg::CV)}});
  for (int64_t l = 0; l < c.L; l++) {
    const LayerW &w = lw_[(size_t)l];
    g->label("layer", (int)l);
    if (c.is_full[(size_t)l]) emit_attn(*g, w, c.sub[(size_t)l], h_, M, T, ss, regs, true);
    else emit_dn(*g, w, c.sub[(size_t)l], M, T, ss, st, inplace);
    emit_mlp(*g, w, h_, M);
  }
  const bool want_logits = mode & 6;
  if (want_logits || (mode & 8)) {
    g->label("final_norm", -1);
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = M; v.cols = H;
    v.s0 = h_; v.rs0 = H * 4;
    v.s1 = final_norm_; v.rs1 = 0;
    v.d = hf_; v.rsD = H * 4;
    v.imm0 = (float)c.eps; v.imm1 = 1.f; v.imm3 = 1.f / (float)H;
    if (!(mode & 8) && (mode & 2) && T > 1) {  // only the last row of each sequence
      v.rows = B; v.s0 = h_ + (T - 1) * H; v.rs0 = T * H * 4;
    }
    g->vec(v);
  }
  if (mode & 4) emit_head(*g, hf_, M, H * 4, amax_, logits_);
  else if (mode & 2) {
    if (mode & 8) emit_head(*g, hf_ + (T - 1) * H, B, T * H * 4, amax_, logits_);
    else emit_head(*g, hf_, B, (T > 1 ? 1 : T) * H * 4, amax_, logits_);
  }
  g->finalize();
  Graph &ref = *g;
  graphs_[key] = std::move(g);
  return ref;
}

// ---------------------------------------------------------------- MTP -----
// One MTP pass over R rows: input hidden rows hid_in (main model, post final
// norm), token ids tok_in (x_{t+1}), positions pos_in; attention uses the MTP
// KV cache (regs).  The normed output of row *sel is selected, the LM head
// produces the greedy draft *draft_out, and the selected hidden is kept in
// msel_h_ for chained drafting.
void Qwen35::emit_mtp(Graph &g, int64_t R, const float *hid_in, const int32_t *tok_in, const int32_t *pos_in,
                      const std::array<int, 6> &regs, bool causal, const int32_t *sel, int32_t *draft_out) {
  const int64_t H = c.H;
  Seq &s = seqs_[0];
  g.label("mtp.embed", -2);
  emit_embed(g, R, tok_in, ef_);
  g.label("mtp.rope", -2);
  g.gather(R, c.rot * 4, rope_, pos_in, cs_, c.rot * 4, c.rot * 4);
  // fc([norm_e(e) ; norm_h(h)]) -> mh_
  g.label("mtp.fc_norm", -2);
  Act a;
  const bool qi = mtp_fc_.is_int();
  for (int part = 0; part < 2; part++) {
    VecOp v;
    v.rows = R; v.cols = H;
    v.s0 = part ? hid_in : ef_; v.rs0 = H * 4;
    v.s1 = part ? mtp_hnorm_ : mtp_enorm_; v.rs1 = 0;
    v.imm0 = (float)c.eps; v.imm1 = 1.f; v.imm3 = 1.f / (float)H;
    if (qi) {
      v.fn = NPU_V_RMSNORM_Q8;
      v.d = xq_ + part * H; v.dtD = NPU_DT_I8; v.rsD = 2 * H;
      v.s2 = xs_ + part * H / 32; v.dt2 = NPU_DT_F16; v.rs2 = 2 * H / 32 * 2;
    } else {
      v.fn = NPU_V_RMSNORM;
      v.d = xf_ + part * H; v.rsD = 2 * H * 4;
    }
    g.vec(v);
  }
  if (qi) { a.q = xq_; a.s = xs_; a.ldq = 2 * H; a.lds = 2 * H / 32 * 2; }
  else { a.f = xf_; a.ldf = 2 * H * 4; }
  g.label("mtp.fc", -2);
  linear(g, mtp_fc_, R, a, mh_, H * 4, false);
  std::vector<Seq *> ss{&s};
  std::vector<std::array<int, 6>> rr{regs};
  g.label("mtp.layer", -2);
  emit_attn(g, mtpw_, -1, mh_, R, (int)R, ss, rr, causal);
  emit_mlp(g, mtpw_, mh_, R);
  g.label("mtp.norm", -2);
  {
    VecOp v;
    v.fn = NPU_V_RMSNORM; v.rows = R; v.cols = H;
    v.s0 = mh_; v.rs0 = H * 4;
    v.s1 = mtp_norm_; v.rs1 = 0;
    v.d = mhid_; v.rsD = H * 4;
    v.imm0 = (float)c.eps; v.imm1 = 1.f; v.imm3 = 1.f / (float)H;
    g.vec(v);
  }
  g.label("mtp.select", -2);
  g.gather(1, H * 4, mhid_, sel, msel_h_, H * 4, H * 4);
  emit_head(g, msel_h_, 1, H * 4, draft_out, logits_ + (logit_rows_ - 1) * c.V);
}

// MTP batch over R rows (prefill chunk or the k+1 rows of the last verify),
// optionally followed by k-1 chained draft steps and the verify step of the
// k+1 tokens [vtok[0], drafts...] -- the whole speculative round in one graph.
Graph &Qwen35::mtp_graph(int R, bool chain_verify, int k) {
  char name[64];
  snprintf(name, sizeof name, "mtp_R%d_%s_k%d", R, chain_verify ? "round" : "batch", k);
  auto it = mgraphs_.find(name);
  if (it != mgraphs_.end()) return *it->second;
  auto g = std::make_unique<Graph>(name);
  const int64_t H = c.H;
  // batch: hidden = hf_ rows of the previous main step, tokens = mtok (prefill: CPU)
  // or amax of the previous verify (round), positions mpos
  const int32_t *btok = chain_verify ? amax_ : mtok_;
  std::array<int, 6> breg{preg::M_LEN, preg::M_COFS, preg::M_KW, preg::M_KSW, preg::M_VW, preg::M_VSW};
  emit_mtp(*g, R, hf_, btok, mpos_, breg, true, msel_, vtok_ + 1);
  if (chain_verify) {
    std::array<int, 6> creg{preg::C_LEN, preg::C_LEN, preg::C_KW, preg::C_KSW, preg::C_VW, preg::C_VSW};
    for (int j = 1; j < k; j++) {
      // input: previous draft vtok[j] and its selected hidden; position mpos[R + j - 1]
      g->label("mtp.chain_copy", -2);
      g->copy2d(1, H * 4, msel_h_, hf_ + (Mmax_ - 1) * H, H * 4, H * 4);
      emit_mtp(*g, 1, hf_ + (Mmax_ - 1) * H, vtok_ + j, mpos_ + R + j - 1, creg, false, msel_ + 1, vtok_ + 1 + j);
      g->label("mtp.chain_regs", -2);
      g->addr(preg::C_LEN, 1);
      g->addr(preg::C_KW, o_.kv8 ? c.D : c.D * 2);
      g->addr(preg::C_VW, o_.kv8 ? c.D : c.D * 2);
      if (o_.kv8) {
        g->addr(preg::C_KSW, c.D / 32 * 2);
        g->addr(preg::C_VSW, 2);
      }
    }
  }
  g->finalize();
  Graph &ref = *g;
  mgraphs_[name] = std::move(g);
  return ref;
}

// ============================================================ execution ===
void Qwen35::run(Graph &g) {
  if (tracing && trace_supported()) {
    traces.emplace_back();
    run_traced(g, traces.back());
    traces.back().tag = trace_tag;
  } else {
    g.run();
  }
}

void Qwen35::set_seq_regs(int b, Seq &s, int T) {
  const int64_t D = c.D, pos = s.pos;
  const int64_t kvb = o_.kv8 ? 1 : 2;
  npu_setr(preg::seq(b, preg::LEN), (uint64_t)(pos + T));
  npu_setr(preg::seq(b, preg::COFS), (uint64_t)npu_f2u((float)pos));
  npu_setr(preg::seq(b, preg::KW), (uint64_t)(uintptr_t)mp(s.k, pos * D * kvb));
  npu_setr(preg::seq(b, preg::VW), (uint64_t)(uintptr_t)mp(s.v, pos * D * kvb));
  if (o_.kv8) {
    npu_setr(preg::seq(b, preg::KSW), (uint64_t)(uintptr_t)mp(s.ks, pos * D / 32 * 2));
    npu_setr(preg::seq(b, preg::VSW), (uint64_t)(uintptr_t)mp(s.vs, pos * 2));
  }
  npu_setr(preg::seq(b, preg::ST), (uint64_t)(uintptr_t)mp(s.dn, s.slot * dn_slot_));
  npu_setr(preg::seq(b, preg::CV), (uint64_t)(uintptr_t)(s.win + s.shift * c.C));
}

void Qwen35::set_mtp_batch_regs(Seq &s, int pos, int R) {
  const int64_t D = c.D, kvb = o_.kv8 ? 1 : 2;
  npu_setr(preg::M_LEN, (uint64_t)(pos + R));
  npu_setr(preg::M_COFS, (uint64_t)npu_f2u((float)pos));
  npu_setr(preg::M_KW, (uint64_t)(uintptr_t)mp(s.mk, pos * D * kvb));
  npu_setr(preg::M_VW, (uint64_t)(uintptr_t)mp(s.mv, pos * D * kvb));
  if (o_.kv8) {
    npu_setr(preg::M_KSW, (uint64_t)(uintptr_t)mp(s.mks, pos * D / 32 * 2));
    npu_setr(preg::M_VSW, (uint64_t)(uintptr_t)mp(s.mvs, pos * 2));
  }
}

void Qwen35::set_mtp_chain_regs(Seq &s, int pos) {
  const int64_t D = c.D, kvb = o_.kv8 ? 1 : 2;
  npu_setr(preg::C_LEN, (uint64_t)(pos + 1));
  npu_setr(preg::C_KW, (uint64_t)(uintptr_t)mp(s.mk, pos * D * kvb));
  npu_setr(preg::C_VW, (uint64_t)(uintptr_t)mp(s.mv, pos * D * kvb));
  if (o_.kv8) {
    npu_setr(preg::C_KSW, (uint64_t)(uintptr_t)mp(s.mks, pos * D / 32 * 2));
    npu_setr(preg::C_VSW, (uint64_t)(uintptr_t)mp(s.mvs, pos * 2));
  }
}

int Qwen35::prefill(int si, const std::vector<int32_t> &toks, std::vector<float> *logits, bool mtp) {
  Seq &s = seqs_[(size_t)si];
  const int n = (int)toks.size();
  if (s.pos + n > Lmax_) throw std::runtime_error("context overflow");
  if (logits) logits->assign((size_t)n * c.V, 0.f);
  int next = -1;
  for (int off = 0; off < n;) {
    const int T = std::min<int>((int)o_.prefill_chunk, n - off);
    const bool last = off + T == n;
    int mode = 1 | (logits ? 4 : (last ? 2 : 0)) | (mtp ? 8 : 0);
    Graph &g = step_graph({si}, T, mode);
    for (int t = 0; t < T; t++) {
      tok_[t] = toks[(size_t)(off + t)];
      posb_[t] = s.pos + t;
    }
    set_seq_regs(0, s, T);
    run(g);
    if (logits) memcpy(logits->data() + (size_t)off * c.V, logits_, (size_t)T * c.V * 4);
    next = logits ? amax_[T - 1] : amax_[0];
    s.pos += T;
    s.shift = T;
    s.slot = 0;
    if (mtp) {
      // MTP KV entries for anchors off..off+T-1: tokens x_{t+1}
      for (int t = 0; t < T; t++) {
        mtok_[t] = (off + t + 1 < n) ? toks[(size_t)(off + t + 1)] : next;
        mpos_[t] = s.pos - T + t;
      }
      msel_[0] = T - 1;
      Graph &mg = mtp_graph(T, false, 0);
      set_mtp_batch_regs(s, s.pos - T, T);
      run(mg);
      s.mtp_pos = s.pos;
    }
    off += T;
  }
  s.hist.insert(s.hist.end(), toks.begin(), toks.end());
  return next;
}

std::vector<int32_t> Qwen35::decode(const std::vector<int> &sids, const std::vector<int32_t> &toks,
                                    std::vector<float> *logits) {
  const int B = (int)sids.size();
  Graph &g = step_graph(sids, 1, 1 | 2);
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    if (s.pos + 1 > Lmax_) throw std::runtime_error("context overflow");
    tok_[b] = toks[(size_t)b];
    posb_[b] = s.pos;
    set_seq_regs(b, s, 1);
  }
  run(g);
  std::vector<int32_t> out((size_t)B);
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    out[(size_t)b] = amax_[b];
    s.pos += 1;
    s.shift = 1;
    s.slot = 0;
    s.hist.push_back(toks[(size_t)b]);
  }
  if (logits) logits->assign(logits_, logits_ + (size_t)B * c.V);
  return out;
}

std::vector<int32_t> Qwen35::verify(int si, const std::vector<int32_t> &toks, std::vector<float> *logits) {
  Seq &s = seqs_[(size_t)si];
  const int T = (int)toks.size();
  if (s.pos + T > Lmax_) throw std::runtime_error("context overflow");
  Graph &g = step_graph({si}, T, 4 | (o_.mtp ? 8 : 0));
  for (int t = 0; t < T; t++) {
    tok_[t] = toks[(size_t)t];
    posb_[t] = s.pos + t;
  }
  set_seq_regs(0, s, T);
  run(g);
  if (logits) logits->assign(logits_, logits_ + (size_t)T * c.V);
  return std::vector<int32_t>(amax_, amax_ + T);
}

void Qwen35::commit(int si, int n, int T) {
  Seq &s = seqs_[(size_t)si];
  (void)T;
  s.pos += n;
  s.shift = n;
  s.slot = n - 1;
}

}  // namespace nl
