// Qwen3.5 (hybrid Gated-DeltaNet + gated full attention) on the NPU.
//
// Every tensor operation is an NPU descriptor; the CPU only fills token /
// position buffers, sets P-registers and issues one npu.exec per step.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "engine.h"
#include "tiles.h"
#include "npu_rocc.h"
#include "npu_ucode_lib.h"
#include "npu_runtime.h"

namespace nl {

uint64_t Qwen35::weight_bytes() const {
  uint64_t b = 0;
  for (auto &w : lw_) {
    b += w.gu.bytes() + w.down.bytes();
    b += w.a.qkv.bytes() + w.a.o.bytes() + w.d.in.bytes() + w.d.out.bytes();
  }
  return b + lm_head_.bytes();
}

std::string Qwen35::describe() const {
  char b[256];
  snprintf(b, sizeof b, "Qwen3.5 H=%lld L=%lld (attn %d, deltanet %d) V=%lld heads %lld/%lld x %lld, lin %lld/%lld x %lld%s",
           (long long)c.H, (long long)c.L, c.n_attn, c.n_dn, (long long)c.V, (long long)c.Hq, (long long)c.Hkv,
           (long long)c.D, (long long)c.Hk, (long long)c.Hv, (long long)c.Dk, c.has_mtp ? ", MTP" : "");
  return b;
}

// =================================================================== setup ==
Qwen35::Qwen35(const NlModel &m, const EngineOpts &o) : Engine(m, o) {
  const Json &j = m.config();
  if (j.gets("arch", "") != "qwen3_5") throw std::runtime_error("not a qwen3_5 model");
  c.H = j["hidden"].i64(); c.L = j["layers"].i64(); c.V = j["vocab"].i64(); c.I = j["inter"].i64();
  c.Hq = j["n_heads"].i64(); c.Hkv = j["n_kv"].i64(); c.D = j["head_dim"].i64(); c.rot = j["rot_dim"].i64();
  c.Hk = j["lin_k_heads"].i64(); c.Hv = j["lin_v_heads"].i64(); c.Dk = j["lin_dk"].i64(); c.Dv = j["lin_dv"].i64();
  c.C = 2 * c.Hk * c.Dk + c.Hv * c.Dv;
  c.theta = j["rope_theta"].num(); c.eps = j["rms_eps"].num();
  c.tie = j["tie"].boolean(); c.has_mtp = j["mtp"].boolean();
  for (auto &e : j["eos"].a) eos.push_back((int)e.i64());
  arch = "qwen3_5";
  vocab = c.V;
  hidden = c.H;
  for (auto &t : j["layer_types"].a) {
    bool f = t.str() == "full";
    c.sub.push_back(f ? c.n_attn++ : c.n_dn++);
    c.is_full.push_back(f);
  }
  if (c.Dk + 1 > NPU_VCHUNK) throw std::runtime_error("gdn_step needs Dk+1 <= 256");
  if (c.Hv % c.Hk) throw std::runtime_error("Hv must be a multiple of Hk");
  if (o_.mtp && !c.has_mtp) throw std::runtime_error("model has no MTP head");
  if (o_.max_seqs > 64) throw std::runtime_error("at most 64 sequences");
  if (o_.mtp && o_.max_seqs == 7) throw std::runtime_error("MTP: 7 sequences collide with the chain registers (<= 6 or >= 8)");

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
  Pmax_ = std::max<int64_t>({Wq, Wdn, 2 * c.I});
  Kmax_ = std::max<int64_t>({H, c.Hv * c.Dv, c.Hq * D, c.I, 2 * H});
  const int64_t M = Mmax_;
  TD_ = 1;
  while (TD_ < o_.max_draft + 1) TD_ *= 2;
  MP_ = M + TD_;
  OR_ = std::max(Tmax_, M);
  alloc_common(M, Kmax_, M);
  h_ = arena_.alloc_t<float>((size_t)(M * H));
  emb_ = arena_.alloc_t<uint16_t>((size_t)(M * H));
  ef_ = arena_.alloc_t<float>((size_t)(M * H));
  proj_ = arena_.alloc_t<float>((size_t)(M * Pmax_));
  conv_ = arena_.alloc_t<float>((size_t)(MP_ * c.C));
  pack_ = arena_.alloc_t<float>((size_t)(MP_ * c.Hv * pack_stride() + 64));
  if (!o_.gdn_vxu) {
    const int64_t Hv = c.Hv, Dk = c.Dk, Dv = c.Dv, TM = Tmax_;
    sc_ = arena_.alloc_t<float>((size_t)(M * Hv * 4 + 64));
    up_ = arena_.alloc_t<float>((size_t)(M * Hv * 2 * Dv));
    do_ = arena_.alloc_t<float>((size_t)(M * Hv * 2 * Dv));
    gam_ = arena_.alloc_t<float>((size_t)(2 * Hv * TM)); bet_ = gam_ + Hv * TM;  // contiguous (gate transpose)
    gtmp_ = arena_.alloc_t<float>((size_t)(MP_ * 2 * Hv));
    if (2 * Hv > Dk) throw std::runtime_error("gate transpose needs 2*Hv <= Dk");
    cum_ = arena_.alloc_t<float>((size_t)(Hv * TM)); ecum_ = arena_.alloc_t<float>((size_t)(Hv * TM));
    dm_ = arena_.alloc_t<float>((size_t)(Hv * TM * TM)); qk_ = arena_.alloc_t<float>((size_t)(Hv * TM * TM));
    kb_ = arena_.alloc_t<float>((size_t)(Hv * TM * Dk)); kbe_ = arena_.alloc_t<float>((size_t)(Hv * TM * Dk));
    qe_ = arena_.alloc_t<float>((size_t)(Hv * TM * Dk)); w_ = arena_.alloc_t<float>((size_t)(Hv * TM * Dk));
    vb_ = arena_.alloc_t<float>((size_t)(Hv * TM * Dv)); u_ = arena_.alloc_t<float>((size_t)(Hv * TM * Dv));
    och_ = arena_.alloc_t<float>((size_t)(Hv * OR_ * Dv)); kdT_ = arena_.alloc_t<float>((size_t)(Hv * Dk * TM));
    const int64_t cmax = std::min<int64_t>(64, TM);
    big_ = arena_.alloc_t<float>((size_t)(Hv * cmax * Hv * cmax));
    xt_ = arena_.alloc_t<float>((size_t)(Hv * cmax * cmax / 2 + 64));
    ident_ = arena_.alloc_t<float>((size_t)(Dk * Dk));
    if (o_.gdn_deferred && o_.max_draft >= 1) {
      const int64_t nd = std::max(1, c.n_dn);
      const int64_t ns = o_.max_seqs, NBH = ns * Hv, TD = TD_;
      packL_ = arena_.alloc_t<float>((size_t)(nd * NBH * TD * pack_stride() + 64));
      dmL_ = arena_.alloc_t<float>((size_t)(nd * NBH * TD * TD));
      ecL_ = arena_.alloc_t<float>((size_t)(nd * NBH * TD));
      lazyR_ = o_.dn_lazy ? std::min(4, std::max(2, o_.dn_lazy_r)) : 1;  // pending updates fit the dot GEMM's N
      uPS_ = lazyR_ * TD * Dv;
      PQ_ = std::max<int64_t>(2, lazyR_) * TD;
      uL_ = arena_.alloc_t<float>((size_t)(nd * NBH * uPS_));
      auto f = [&](int64_t n) { return arena_.alloc_t<float>((size_t)(n + 64)); };
      gamB_ = f(NBH * TD); betB_ = f(NBH * TD); cumB_ = f(NBH * TD);
      kbB_ = f(NBH * TD * Dk); vbB_ = f(NBH * TD * Dv); kbeB_ = f(NBH * TD * Dk); qkB_ = f(NBH * TD * TD);
      bigB_ = f(NBH * TD * (TD + 1)); xtB_ = f(NBH * TD * TD / 2); wqB_ = f(NBH * 2 * TD * Dk);
      xB_ = f(NBH * 2 * TD * Dv); ochB_ = f(NBH * TD * Dv); kdB_ = f(NBH * Dk * PQ_); fxe_ = f(NBH); fxd_ = f(NBH * TD);
      aqB_ = f(NBH * 2 * TD * Dk); pqB_ = f(NBH * 2 * TD * PQ_); dgB_ = f(NBH * 2 * TD * 4 * PQ_); gB_ = f(NBH * TD); fB_ = f(NBH * 2 * TD * TD); yB_ = f(NBH * 2 * TD * Dv);
      if (o_.dn_lazy) {
        pkdL_ = arena_.alloc_t<float>((size_t)(nd * NBH * (lazyR_ - 1) * TD * Dk + 64));
        peL_ = arena_.alloc_t<float>((size_t)(nd * NBH + 64));
        kB2_ = f(NBH * lazyR_ * TD * Dk); ccB_ = f(NBH * 2 * TD * (lazyR_ - 1) * TD); foldA_ = f(NBH * lazyR_ * TD * Dk);
        fxe2_ = f(NBH);
      }
      fxidx_ = arena_.alloc_t<int32_t>((size_t)NBH);
    }
    for (int64_t i = 0; i < Dk; i++) ident_[i * Dk + i] = 1.f;
  }
  qn_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
  kn_ = arena_.alloc_t<float>((size_t)(M * c.Hkv * D));
  q8_ = arena_.alloc_t<int8_t>((size_t)(M * c.Hq * D));
  qs_ = arena_.alloc_t<uint16_t>((size_t)(M * c.Hq * D / 32));
  ao_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
  if (o_.max_draft >= 1) aog_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
  if (o_.v_nk) {
    if (!o_.kv8 || o_.kv4 || o_.kv_rot) throw std::runtime_error("--v-layout nk needs the int8 KV cache");
    vq_ = arena_.alloc_t<int8_t>((size_t)(M * c.Hkv * D));
  }
  if (o_.kv_rot) {
    if (D & (D - 1)) throw std::runtime_error("--kv-rot needs a power-of-two head dim");
    had_ = arena_.alloc_t<float>((size_t)(D * D));
    const float sc = 1.f / std::sqrt((float)D);
    for (int64_t i = 0; i < D; i++)
      for (int64_t j = 0; j < D; j++) had_[i * D + j] = (__builtin_popcountll((uint64_t)(i & j)) & 1) ? -sc : sc;
    qr_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
    kr_ = arena_.alloc_t<float>((size_t)(M * c.Hkv * D));
    vr_ = arena_.alloc_t<float>((size_t)(M * c.Hkv * D));
    ar_ = arena_.alloc_t<float>((size_t)(M * c.Hq * D));
  }
  go_ = arena_.alloc_t<float>((size_t)(M * c.Hv * c.Dv));
  hf_ = arena_.alloc_t<float>((size_t)(M * H));
  S_ = arena_.alloc_t<float>((size_t)(c.Hq * Tmax_ * Lmax_));
  p8_ = arena_.alloc_t<int8_t>((size_t)(c.Hq * Tmax_ * Lmax_));
  ps_ = arena_.alloc_t<float>((size_t)(c.Hq * Tmax_ * Lmax_ / 32));
  if (o_.shared_prefix > 0) {
    if (!o_.kv8 || o_.v_nk || !aog_) throw std::runtime_error("--shared-prefix needs the int8 / int4 KV cache, V K x N and MTP");
    Ssh_ = arena_.alloc_t<float>((size_t)(c.Hq * M * Lmax_));
    p8sh_ = arena_.alloc_t<int8_t>((size_t)(c.Hq * M * Lmax_));
    pssh_ = arena_.alloc_t<float>((size_t)(c.Hq * M * Lmax_ / 32));
  }
  cs_ = arena_.alloc_t<float>((size_t)(M * c.rot));
  if (o_.mtp) {
    mh_ = arena_.alloc_t<float>((size_t)(M * H));
    mhid_ = arena_.alloc_t<float>((size_t)(M * H));
    msel_h_ = arena_.alloc_t<float>((size_t)(M * H));
    vtok_ = arena_.alloc_t<int32_t>((size_t)M);
    mtok_ = arena_.alloc_t<int32_t>((size_t)M);
    mpos_ = arena_.alloc_t<int32_t>((size_t)M);
    msel_ = arena_.alloc_t<int32_t>(16);  // [0] = selected batch row, [1] = 0 (chain)
    mdr_ = arena_.alloc_t<int32_t>((size_t)(o_.max_seqs * std::max(1, o_.max_draft)));
    mbsel_ = arena_.alloc_t<int32_t>((size_t)o_.max_seqs);
    mcpos_ = arena_.alloc_t<int32_t>((size_t)(o_.max_seqs * std::max(1, o_.max_draft)));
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
  // per-token state slots for verify steps; a deferred verify keeps the state in slot 0 (fix-up after acceptance)
  n_slots_ = deferred(o_.max_draft + 1) || o_.max_draft < 1 ? 1 : o_.max_draft + 1;
  k_layer_ = c.Hkv * Lmax_ * kv_row(D);
  v_layer_ = k_layer_;
  ks_layer_ = o_.kv8 ? c.Hkv * Lmax_ * D / 32 * 2 : 0;
  vs_layer_ = o_.kv8 ? c.Hkv * Lmax_ * 2 : 0;
  // DeltaNet states [layer][slot][seq][head]... and conv windows [seq][layer][3+TD][C] (uniform strides so batched
  // T=1 steps can address all sequences in one descriptor): the 3 state rows and a decode / verify step's T <= TD rows;
  // a prefill chunk of more rows runs its conv in one shared window [layer][3+Tmax][C], its state rows copied in at
  // the start of the step and the last 3 rows back at the end
  dn_state_ = o_.gdn_vxu ? c.Hv * c.Dv * (c.Dk + 1) * 4 : c.Hv * c.Dk * c.Dv * sb();
  dn_slot_ = dn_state_ * o_.max_seqs;
  dn_layer_ = dn_slot_ * n_slots_;
  win_layer_ = (3 + TD_) * c.C * 4;
  pwin_layer_ = (3 + Tmax_) * c.C * 4;
  pwin_ = static_cast<char *>(arena_.alloc((size_t)(pwin_layer_ * std::max(1, c.n_dn))));
  dn_all_ = static_cast<char *>(arena_.alloc((size_t)(dn_layer_ * std::max(1, c.n_dn))));
  win_all_ = static_cast<char *>(arena_.alloc((size_t)(win_layer_ * std::max(1, c.n_dn) * o_.max_seqs)));
  seqs_.resize((size_t)o_.max_seqs);
  rtab_E_ = std::max<int64_t>(1, c.n_attn) + (o_.mtp ? 1 + std::max(1, o_.max_draft) : 0);
  if (o_.max_seqs > 7 || o_.mtp) rtab_ = static_cast<uint64_t *>(arena_.alloc((size_t)(o_.max_seqs * rtab_E_ * RTAB_W * 8)));
  if (o_.max_seqs > 7) {
    stab_ = static_cast<uint64_t *>(arena_.alloc((size_t)o_.max_seqs * std::max(1, c.n_dn) * 8));
    ctab_ = static_cast<uint64_t *>(arena_.alloc((size_t)o_.max_seqs * 8));
  }
  for (size_t i = 0; i < seqs_.size(); i++) {
    seqs_[i].idx = (int)i;
    alloc_seq(seqs_[i]);
  }
}

Qwen35::~Qwen35() = default;

void Qwen35::alloc_seq(Seq &s) {
  s.k = arena_.alloc((size_t)(k_layer_ * c.n_attn));
  s.v = arena_.alloc((size_t)(v_layer_ * c.n_attn));
  if (o_.kv8) {
    s.ks = arena_.alloc((size_t)(ks_layer_ * c.n_attn));
    s.vs = arena_.alloc((size_t)(vs_layer_ * c.n_attn));
  }
  s.win = reinterpret_cast<float *>(win_all_ + (int64_t)s.idx * win_layer_ * c.n_dn);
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
  s.pos = s.shift = s.slot = s.mtp_pos = s.pend = s.npend = 0;
  s.hist.clear();
  for (int l = 0; l < c.n_dn; l++)
    for (int j = 0; j < n_slots_; j++) memset(dn_addr(si, j, l), 0, (size_t)dn_state_);
  memset(s.win, 0, (size_t)(win_layer_ * c.n_dn));
}

// ============================================================ primitives ===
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

// ---------------------------------------------------------- attention -----
// regs[b] = {len, cofs, kw, ksw, vw, vsw}; cache bases come from ss[b] (+ aidx
// layer offset), or the MTP cache when aidx < 0.
void Qwen35::emit_attn(Graph &g, const LayerW &w, int aidx, float *res, int64_t M, int T, const std::vector<Seq *> &ss,
                       const std::vector<std::array<int, 6>> &regs, bool causal, bool rowwise) {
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
  // kv_rot: q' = q H, k' = k H, v' = v H per head (H orthonormal and symmetric: q'.k' = q.k); the cached K/V and
  // the int4 quantisers see the rotated vectors, whose energy is spread over all D channels (QuaRot-style)
  const float *qsrc = qn_, *ksrc = kn_, *vsrc = proj_ + Hq * 2 * D + Hkv * D;
  int64_t v_rs = Wq * 4, v_bs = D * 4;  // V source: row stride (token), batch stride (head)
  if (o_.kv_rot) {
    g.label(P + "kv_rot", layer);
    auto rot = [&](const float *A, int64_t rows, int64_t batch, int64_t bsA, float *C) {
      GemmOp r;
      r.batch = batch; r.M = rows; r.N = D; r.K = D;
      r.A = A; r.lda = D * 4; r.bsA = bsA;
      r.B = had_; r.ldb = D * 4; r.bsB = 0;
      r.C = C; r.ldc = D * 4; r.bsC = rows * D * 4;
      g.gemm(r);
    };
    rot(qn_, M * Hq, 1, 0, qr_);
    rot(kn_, M * Hkv, 1, 0, kr_);
    rot(vsrc, Hkv, M, Wq * 4, vr_);
    qsrc = qr_; ksrc = kr_; vsrc = vr_; v_rs = Hkv * D * 4;
  }
  const float scale = 1.f / std::sqrt((float)D);
  // Speculative verify (kv8, rowwise, 1 < T <= 8): the G query heads x T rows of a KV head are the M rows of one QK
  // and one P.V GEMM, so the engine streams K and V once per KV head and block of mres x mt rows (before: K once per
  // query head, V once per row).  q is quantised per sequence into [head][t][D] (the GEMM rows of a KV head
  // contiguous), the causal softmax masks c > pos + t (P' = 0 past each row's length) and P.V runs over the longest
  // row; its output rows [head][t] are copied back to [t][head].  Bit-identical to the per-row form.
  const bool grouped = o_.kv8 && rowwise && T > 1 && T <= 8 && aog_ && G * T <= 64;
  // scores in fp16 (--attn-scores f16) where only the fused softmax + P' quantisers read them
  const bool s16 = o_.attn_s16 && o_.kv8 && (T == 1 || (rowwise && T <= 8) || causal);
  const int64_t ssb = s16 ? 2 : 4;
  const int sdt = s16 ? NPU_DT_F16 : NPU_DT_F32;
  auto Sp = [&](int64_t off) { return (const void *)((const char *)S_ + off * ssb); };
  if (o_.kv8 && !grouped) {
    g.label(P + "q_quant", layer);
    {
      VecOp v;
      v.fn = NPU_V_QUANT_Q8; v.rows = M * Hq; v.cols = D;
      v.s0 = qsrc; v.rs0 = D * 4;
      v.d = q8_; v.dtD = NPU_DT_I8; v.rsD = D;
      v.s2 = qs_; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2;
      g.vec(v);
    }
  }
  // batched MTP drafting with a window (--mtp-window): K, K scales, V, V scales are read from the window start (P[0..3],
  // free in the batched MTP graph); the table's length and causal offset are relative to it
  const bool mwin = aidx < 0 && rtab_emit_ && rtab_mtp_ >= 0 && o_.mtp_window > 0;
  if (mwin && !o_.kv8) throw std::runtime_error("--mtp-window needs the int8 / int4 KV cache");
  static constexpr int WIN[4] = {0, 1, 2, 3};
  // --shared-prefix (a batched verify whose sequences share their first Sx positions): the batch's rows of a KV head are
  // one QK GEMM and one P.V GEMM over the prefix, which stream its K / V once (sequence 0's cache: the rows are the same
  // in every sequence), then each sequence's own positions [Sx, len) as before, its P.V accumulating onto the prefix's.
  // Queries, scores, P' and outputs in [KV head][sequence][G][T] order.  The QK and softmax are bit-identical to the
  // grouped form; P.V sums the prefix and the rest separately (fp32, as the sequencer's K split).
  const int64_t Sx = (aidx >= 0 && !mwin) ? shp_emit_ : 0;
  const bool shp = Sx > 0 && grouped && o_.kv8 && !o_.v_nk && ss.size() > 1;
  if (shp) {
    const int64_t B = (int64_t)ss.size(), GT = G * T, BGT = B * GT;
    auto sh8 = [&](int64_t off) { return (void *)((char *)Ssh_ + off * ssb); };
    auto caches = [&](size_t b, void *&kc, void *&vc, void *&ksc, void *&vsc) {
      Seq &s = *ss[b];
      kc = mp(s.k, aidx * k_layer_); vc = mp(s.v, aidx * v_layer_);
      ksc = mp(s.ks, aidx * ks_layer_); vsc = mp(s.vs, aidx * vs_layer_);
    };
    auto load_regs = [&](size_t b) {
      if (!rtab_emit_) return;
      g.label(P + "regs", layer);
      const uint64_t *e = rtab_at((int)b, aidx);
      for (int k = 0; k < 6; k++) g.loadr(regs[b][(size_t)k], e + k);
    };
    for (size_t b = 0; b < ss.size(); b++) {  // this step's K / V rows into each sequence's cache
      const auto &R = regs[b];
      const int64_t r0 = (int64_t)b * T;
      void *kc, *vc, *ksc, *vsc;
      caches(b, kc, vc, ksc, vsc);
      load_regs(b);
      g.label(P + "kv_write", layer);
      VecOp v;
      v.fn = kv_kquant(); v.rows = T; v.cols = D; v.batch = Hkv;
      v.s0 = ksrc + r0 * Hkv * D; v.rs0 = Hkv * D * 4; v.bs0 = D * 4;
      v.d = kc; v.dtD = kv_qdt(); v.rsD = kv_row(D); v.bsD = L * kv_row(D);
      v.s2 = ksc; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = L * D / 32 * 2;
      v.ind = {{10, R[2]}, {12, R[3]}};
      g.vec(v);
      VecOp u;
      u.fn = kv_vquant(); u.rows = T; u.cols = D; u.batch = Hkv;
      u.s0 = vsrc + r0 * (v_rs / 4); u.rs0 = v_rs; u.bs0 = v_bs;
      u.d = vc; u.dtD = kv_qdt(); u.rsD = kv_row(D); u.bsD = L * kv_row(D);
      u.s2 = vsc; u.dt2 = NPU_DT_F16; u.rs2 = 2; u.cs2 = 1; u.bs2 = L * 2;
      u.ind = {{10, R[4]}, {12, R[5]}};
      g.vec(u);
    }
    g.label(P + "q_quant", layer);
    for (int64_t j = 0; j < Hq; j++) {  // query head j = h G + g: rows t, batch the sequences, into [h][b][g][t][D]
      const int64_t h = j / G, gg = j % G;
      VecOp v;
      v.fn = NPU_V_QUANT_Q8; v.rows = T; v.cols = D; v.batch = B;
      v.s0 = qsrc + j * D; v.rs0 = Hq * D * 4; v.bs0 = T * Hq * D * 4;
      v.d = q8_ + (h * BGT + gg * T) * D; v.dtD = NPU_DT_I8; v.rsD = D; v.bsD = GT * D;
      v.s2 = qs_ + (h * BGT + gg * T) * D / 32; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = GT * D / 32 * 2;
      g.vec(v);
    }
    void *kc0, *vc0, *ksc0, *vsc0;
    caches(0, kc0, vc0, ksc0, vsc0);
    auto qk_gemm = [&](int64_t rows, const int8_t *A, const uint16_t *SA, const void *Bk, const void *SBk, void *C) {
      GemmOp qk;
      qk.batch = Hkv; qk.bdiv = 1; qk.M = rows; qk.N = Sx; qk.K = D;
      qk.A = A; qk.dtA = NPU_DT_I8; qk.lda = D; qk.bsA = BGT * D;
      qk.SA = SA; qk.ldsa = D / 32 * 2; qk.bsSA = BGT * D / 32 * 2;
      qk.B = Bk; qk.dtB = kv_qdt(); qk.ldb = kv_row(D); qk.bsB = L * kv_row(D);
      qk.SB = SBk; qk.ldsb = D / 32 * 2; qk.bsSB = L * D / 32 * 2; qk.dtS = NPU_DT_F16;
      qk.C = C; qk.dtC = sdt; qk.ldc = L * ssb; qk.bsC = BGT * L * ssb;
      qk.alpha = scale;
      return qk;
    };
    g.label(P + "qk", layer);
    g.gemm(qk_gemm(BGT, q8_, qs_, kc0, ksc0, Ssh_));  // the prefix, all sequences
    for (size_t b = 0; b < ss.size(); b++) {  // each sequence's positions [Sx, len)
      const auto &R = regs[b];
      void *kc, *vc, *ksc, *vsc;
      caches(b, kc, vc, ksc, vsc);
      load_regs(b);
      g.label(P + "qk", layer);
      const int64_t rb = (int64_t)b * GT;
      GemmOp qk = qk_gemm(GT, q8_ + rb * D, qs_ + rb * D / 32, mp(kc, Sx * kv_row(D)), mp(ksc, Sx * D / 32 * 2),
                          sh8(rb * L + Sx));
      qk.ind = {{3, R[0]}};
      g.addr(R[0], -Sx);
      g.gemm(qk);
      g.addr(R[0], Sx);
      for (int64_t h = 0; h < Hkv; h++) {
        g.label(P + "softmax", layer);
        VecOp v;
        const int64_t o = (h * B + (int64_t)b) * GT * L;
        v.fn = NPU_V_SOFTMAX_PQ2_CAUSAL; v.rows = T; v.cols = 1; v.batch = G;
        v.s0 = sh8(o); v.dt0 = sdt; v.rs0 = L * ssb; v.bs0 = T * L * ssb;
        v.s1 = (uint16_t *)vsc + h * L; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = 0;
        v.d = p8sh_ + o; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = T * L;
        v.s2 = pssh_ + o / 32; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = T * L / 32 * 4;
        v.imm0 = 1.f;
        v.ind = {{3, R[0]}, {24, R[1]}};
        g.vec(v);
      }
    }
    auto pv_gemm = [&](int64_t rows, const int8_t *A, const float *SA, const void *Bv, float *C) {
      GemmOp pv;
      pv.batch = Hkv; pv.bdiv = 1; pv.M = rows; pv.N = D; pv.K = Sx;
      pv.A = A; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = BGT * L;
      pv.SA = SA; pv.ldsa = L / 32 * 4; pv.bsSA = BGT * L / 32 * 4; pv.dtS = NPU_DT_F32;
      pv.B = Bv; pv.dtB = kv_qdt(); pv.ldb = kv_row(D); pv.bsB = L * kv_row(D); pv.flags = NPU_GF_B_KN;
      pv.C = C; pv.dtC = NPU_DT_F32; pv.ldc = D * 4; pv.bsC = BGT * D * 4;
      return pv;
    };
    g.label(P + "pv", layer);
    g.gemm(pv_gemm(BGT, p8sh_, pssh_, vc0, aog_));  // the prefix, all sequences
    for (size_t b = 0; b < ss.size(); b++) {  // + each sequence's positions [Sx, len)
      const auto &R = regs[b];
      void *kc, *vc, *ksc, *vsc;
      caches(b, kc, vc, ksc, vsc);
      load_regs(b);
      g.label(P + "pv", layer);
      const int64_t rb = (int64_t)b * GT;
      GemmOp pv = pv_gemm(GT, p8sh_ + rb * L + Sx, pssh_ + (rb * L + Sx) / 32, mp(vc, Sx * kv_row(D)), aog_ + rb * D);
      pv.flags |= NPU_GF_ACCUM; pv.beta = 1.f;
      pv.ind = {{4, R[0]}};
      g.addr(R[0], -Sx);
      g.gemm(pv);
      g.addr(R[0], Sx);
    }
    g.label(P + "pv_copy", layer);
    for (int64_t j = 0; j < Hq; j++) {  // [h][b][g][t][D] -> [b t][j][D]
      const int64_t h = j / G, gg = j % G;
      VecOp cp;
      cp.fn = NPU_V_COPY; cp.rows = T; cp.cols = D; cp.batch = B;
      cp.s0 = aog_ + (h * BGT + gg * T) * D; cp.rs0 = D * 4; cp.bs0 = GT * D * 4;
      cp.d = ao_ + j * D; cp.rsD = Hq * D * 4; cp.bsD = T * Hq * D * 4;
      g.vec(cp);
    }
    g.label(P + "regs", layer);
    for (size_t b = 0; b < ss.size(); b++) {  // each sequence's cache write pointers to the next attention layer
      const auto &R = regs[b];
      g.addr(R[2], k_layer_);
      g.addr(R[4], v_layer_);
      g.addr(R[3], ks_layer_);
      g.addr(R[5], vs_layer_);
    }
  }
  for (size_t b = 0; !shp && b < ss.size(); b++) {
    Seq &s = *ss[b];
    const auto &R = regs[b];
    const int64_t r0 = (int64_t)b * T;
    if (rtab_emit_ && (aidx >= 0 || rtab_mtp_ >= 0)) {  // shared register bank: this sequence's values for this layer
      g.label(P + "regs", layer);
      const uint64_t *e = rtab_at((int)b, aidx >= 0 ? aidx : std::max<int64_t>(1, c.n_attn) + rtab_mtp_);
      for (int k = 0; k < 6; k++)
        if (o_.kv8 || (k != 3 && k != 5)) g.loadr(R[(size_t)k], e + k);
      if (mwin)  // MTP window: the read bases of the K / K-scale / V / V-scale caches at the window start
        for (int k = 0; k < 4; k++) g.loadr(WIN[k], e + 6 + k);
    }
    void *kc = aidx >= 0 ? mp(s.k, aidx * k_layer_) : s.mk;
    void *vc = aidx >= 0 ? mp(s.v, aidx * v_layer_) : s.mv;
    void *ksc = aidx >= 0 ? mp(s.ks, aidx * ks_layer_) : s.mks;
    void *vsc = aidx >= 0 ? mp(s.vs, aidx * vs_layer_) : s.mvs;
    if (o_.kv8) {
      g.label(P + "kv_write", layer);
      VecOp v;  // K: int8 + fp16 block-32 scales along head_dim
      v.fn = kv_kquant(); v.rows = T; v.cols = D; v.batch = Hkv;
      v.s0 = ksrc + r0 * Hkv * D; v.rs0 = Hkv * D * 4; v.bs0 = D * 4;
      v.d = kc; v.dtD = kv_qdt(); v.rsD = kv_row(D); v.bsD = L * kv_row(D);
      v.s2 = ksc; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = L * D / 32 * 2;
      v.ind = {{10, R[2]}, {12, R[3]}};
      g.vec(v);
      VecOp u;  // V: int8 + one fp16 scale per token and head
      u.fn = kv_vquant(); u.rows = T; u.cols = D; u.batch = Hkv;
      u.s0 = vsrc + r0 * (v_rs / 4); u.rs0 = v_rs; u.bs0 = v_bs;
      u.d = vc; u.dtD = kv_qdt(); u.rsD = kv_row(D); u.bsD = L * kv_row(D);
      u.s2 = vsc; u.dt2 = NPU_DT_F16; u.rs2 = 2; u.cs2 = 1; u.bs2 = L * 2;
      u.ind = {{10, R[4]}, {12, R[5]}};
      if (o_.v_nk) {  // quantise token-major into vq_, then each (head, token) row into column pos + t of [D][Lmax]
        u.d = vq_ + r0 * Hkv * D; u.rsD = Hkv * D; u.bsD = D;
        u.ind = {{12, R[5]}};
      }
      g.vec(u);
      if (o_.v_nk) {
        int64_t at = 0;  // R[4] - (this layer's V write base + pos)
        for (int64_t h = 0; h < Hkv; h++)
          for (int t = 0; t < T; t++) {
            const int64_t want = h * D * L + t;
            if (want != at) g.addr(R[4], want - at);
            at = want;
            g.copy2d(D, 1, vq_ + ((r0 + t) * Hkv + h) * D, nullptr, 1, L, {{10, R[4]}});
          }
        if (at) g.addr(R[4], -at);
      }
      if (grouped) {
        g.label(P + "q_quant", layer);
        VecOp v;  // rows of this sequence's T tokens, one batch entry per query head: [head][t][D]
        v.fn = NPU_V_QUANT_Q8; v.rows = T; v.cols = D; v.batch = Hq;
        v.s0 = qsrc + r0 * Hq * D; v.rs0 = Hq * D * 4; v.bs0 = D * 4;
        v.d = q8_ + r0 * Hq * D; v.dtD = NPU_DT_I8; v.rsD = D; v.bsD = T * D;
        v.s2 = qs_ + r0 * Hq * D / 32; v.dt2 = NPU_DT_F16; v.rs2 = D / 32 * 2; v.bs2 = T * D / 32 * 2;
        g.vec(v);
      }
      g.label(P + "qk", layer);
      GemmOp qk;
      qk.batch = Hq; qk.bdiv = G; qk.M = T; qk.N = 1; qk.K = D;
      qk.A = q8_ + r0 * Hq * D; qk.dtA = NPU_DT_I8; qk.lda = Hq * D; qk.bsA = D;
      qk.SA = qs_ + r0 * Hq * D / 32; qk.ldsa = Hq * D / 32 * 2; qk.bsSA = D / 32 * 2;
      qk.B = kc; qk.dtB = kv_qdt(); qk.ldb = kv_row(D); qk.bsB = L * kv_row(D);
      qk.SB = ksc; qk.ldsb = D / 32 * 2; qk.bsSB = L * D / 32 * 2; qk.dtS = NPU_DT_F16;
      qk.C = S_; qk.dtC = sdt; qk.ldc = L * ssb; qk.bsC = T * L * ssb;
      if (T == 1) {  // decode: the G query heads of a KV head are the M rows of one GEMM (K read once per KV head)
        qk.batch = Hkv; qk.bdiv = 1; qk.M = G;
        qk.lda = D; qk.bsA = G * D;
        qk.ldsa = D / 32 * 2; qk.bsSA = G * D / 32 * 2;
        qk.ldc = L * ssb; qk.bsC = G * L * ssb;
      } else if (grouped) {  // verify: rows (g, t) of a KV head; scores in the same [head][t][L] layout as before
        qk.batch = Hkv; qk.bdiv = 1; qk.M = G * T;
        qk.lda = D; qk.bsA = G * T * D;
        qk.ldsa = D / 32 * 2; qk.bsSA = G * T * D / 32 * 2;
        qk.ldc = L * ssb; qk.bsC = G * T * L * ssb;
      }
      qk.alpha = scale;
      qk.ind = {{3, R[0]}};
      if (mwin) { qk.ind.push_back({10, WIN[0]}); qk.ind.push_back({12, WIN[1]}); }
      g.gemm(qk);
    } else {
      g.label(P + "kv_write", layer);
      VecOp v;
      v.fn = NPU_V_COPY; v.rows = T; v.cols = D; v.batch = Hkv;
      v.s0 = kn_ + r0 * Hkv * D; v.rs0 = Hkv * D * 4; v.bs0 = D * 4;
      v.d = kc; v.dtD = kv_dt(); v.rsD = D * kv_bytes(); v.bsD = L * D * kv_bytes();
      v.ind = {{10, R[2]}};
      g.vec(v);
      v.s0 = proj_ + r0 * Wq + Hq * 2 * D + Hkv * D; v.rs0 = Wq * 4;
      v.d = vc; v.ind = {{10, R[4]}};
      g.vec(v);
      g.label(P + "qk", layer);
      GemmOp qk;
      qk.batch = Hq; qk.bdiv = G; qk.M = T; qk.N = 1; qk.K = D;
      qk.A = qn_ + r0 * Hq * D; qk.dtA = NPU_DT_F32; qk.lda = Hq * D * 4; qk.bsA = D * 4;
      qk.B = kc; qk.dtB = kv_dt(); qk.ldb = D * kv_bytes(); qk.bsB = L * D * kv_bytes();
      qk.C = S_; qk.dtC = NPU_DT_F32; qk.ldc = L * 4; qk.bsC = T * L * 4;
      qk.alpha = scale;
      qk.ind = {{3, R[0]}};
      g.gemm(qk);
    }
    // Attention tail.  KV8 decode (T = 1) and verify (rowwise, T <= 8): one
    // two-pass fused softmax + P' quantisation and an M = 1 P.V GEMM per query
    // row, with the KV length of row t (pos + t + 1) in P[LEN] (stepped by ADDR),
    // so a verify row performs exactly the arithmetic of the decode step at that
    // position (speculative output == greedy output).  Prefill / long T: causal
    // softmax over all rows + QUANT_Q8_PRESCALE + one GEMM.
    const bool per_row = o_.kv8 && (T == 1 || (rowwise && T <= 8));
    if (grouped) {
      // P[LEN] holds the last row's length (pos + T): softmax and P.V run over it, rows masked causally
      for (int64_t h = 0; h < Hkv; h++) {
        g.label(P + "softmax", layer);
        VecOp v;
        v.fn = NPU_V_SOFTMAX_PQ2_CAUSAL; v.rows = T; v.cols = 1; v.batch = G;
        v.s0 = Sp(h * G * T * L); v.dt0 = sdt; v.rs0 = L * ssb; v.bs0 = T * L * ssb;
        v.s1 = (uint16_t *)vsc + h * L; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = 0;
        v.d = p8_ + h * G * T * L; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = T * L;
        v.s2 = ps_ + h * G * T * L / 32; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = T * L / 32 * 4;
        v.imm0 = 1.f;
        v.ind = {{3, R[0]}, {24, R[1]}};
        g.vec(v);
      }
      g.label(P + "pv", layer);
      GemmOp pv;
      pv.batch = Hkv; pv.bdiv = 1; pv.M = G * T; pv.N = D; pv.K = 1;
      pv.A = p8_; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = G * T * L;
      pv.SA = ps_; pv.ldsa = L / 32 * 4; pv.bsSA = G * T * L / 32 * 4; pv.dtS = NPU_DT_F32;
      pv.B = vc; pv.dtB = kv_qdt(); pv.ldb = o_.v_nk ? L : kv_row(D); pv.bsB = L * kv_row(D); pv.flags = o_.v_nk ? 0 : NPU_GF_B_KN;
      pv.C = aog_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = D * 4; pv.bsC = G * T * D * 4;
      pv.ind = {{4, R[0]}};
      g.gemm(pv);
      g.label(P + "pv_copy", layer);
      VecOp cp;  // [head][t][D] -> [t][head][D]
      cp.fn = NPU_V_COPY; cp.rows = T; cp.cols = D; cp.batch = Hq;
      cp.s0 = aog_ + r0 * Hq * D; cp.rs0 = D * 4; cp.bs0 = T * D * 4;
      cp.d = ao_ + r0 * Hq * D; cp.rsD = Hq * D * 4; cp.bsD = D * 4;
      g.vec(cp);
    } else if (per_row) {
      if (T > 1) g.addr(R[0], -(T - 1));
      for (int t = 0; t < T; t++) {
        g.label(P + "softmax", layer);
        VecOp v;
        v.fn = NPU_V_SOFTMAX_PQ2_DEC; v.rows = G; v.cols = 1; v.batch = Hkv;
        v.s0 = Sp((int64_t)t * L); v.dt0 = sdt; v.rs0 = T * L * ssb; v.bs0 = G * T * L * ssb;
        v.s1 = vsc; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = L * 2;
        v.d = p8_ + (int64_t)t * L; v.dtD = NPU_DT_I8; v.rsD = T * L; v.bsD = G * T * L;
        v.s2 = ps_ + (int64_t)t * L / 32; v.dt2 = NPU_DT_F32; v.rs2 = T * L / 32 * 4; v.bs2 = G * T * L / 32 * 4;
        v.imm0 = 1.f;
        v.ind = {{3, R[0]}};
        if (mwin) v.ind.push_back({8, WIN[3]});
        g.vec(v);
        g.label(P + "pv", layer);
        GemmOp pv;
        pv.batch = Hq; pv.bdiv = G; pv.M = 1; pv.N = D; pv.K = 1;
        pv.A = p8_ + (int64_t)t * L; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = T * L;
        pv.SA = ps_ + (int64_t)t * L / 32; pv.ldsa = L / 32 * 4; pv.bsSA = T * L / 32 * 4; pv.dtS = NPU_DT_F32;
        pv.B = vc; pv.dtB = kv_qdt(); pv.ldb = o_.v_nk ? L : kv_row(D); pv.bsB = L * kv_row(D); pv.flags = o_.v_nk ? 0 : NPU_GF_B_KN;
        pv.C = ao_ + (r0 + t) * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
        // the G query heads of a KV head are the M rows of one GEMM (V read once per KV head); their P' rows are
        // T*L apart, their output rows D apart (bit-identical to one GEMM per head)
        pv.batch = Hkv; pv.bdiv = 1; pv.M = G;
        pv.lda = T * L; pv.bsA = G * T * L;
        pv.ldsa = T * L / 32 * 4; pv.bsSA = G * T * L / 32 * 4;
        pv.ldc = D * 4; pv.bsC = G * D * 4;
        pv.ind = {{4, R[0]}};
        if (mwin) pv.ind.push_back({10, WIN[2]});
        g.gemm(pv);
        if (T > 1 && t + 1 < T) g.addr(R[0], 1);
      }
    } else if (o_.kv8 && causal && T > 1) {
      // prefill chunk: the fused causal softmax + P' quantiser per KV head (two passes over the scores, S not
      // rewritten; before: SOFTMAX's three passes writing normalised P, then QUANT_Q8_PRESCALE reading it back)
      for (int64_t h = 0; h < Hkv; h++) {
        g.label(P + "softmax", layer);
        VecOp v;
        v.fn = NPU_V_SOFTMAX_PQ2_CAUSAL; v.rows = T; v.cols = 1; v.batch = G;
        v.s0 = Sp(h * G * T * L); v.dt0 = sdt; v.rs0 = L * ssb; v.bs0 = T * L * ssb;
        v.s1 = (uint16_t *)vsc + h * L; v.dt1 = NPU_DT_F16; v.rs1 = 0; v.bs1 = 0;
        v.d = p8_ + h * G * T * L; v.dtD = NPU_DT_I8; v.rsD = L; v.bsD = T * L;
        v.s2 = ps_ + h * G * T * L / 32; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = T * L / 32 * 4;
        v.imm0 = 1.f;
        v.ind = {{3, R[0]}, {24, R[1]}};
        if (mwin) v.ind.push_back({8, WIN[3]});
        g.vec(v);
        if (mwin) g.addr(WIN[3], L * 2);  // the next KV head's V scales
      }
      if (mwin) g.addr(WIN[3], -Hkv * L * 2);
      g.label(P + "pv", layer);
      GemmOp pv;
      pv.batch = Hq; pv.bdiv = G; pv.M = T; pv.N = D; pv.K = 1;
      pv.A = p8_; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = T * L;
      pv.SA = ps_; pv.ldsa = L / 32 * 4; pv.bsSA = T * L / 32 * 4; pv.dtS = NPU_DT_F32;
      pv.B = vc; pv.dtB = kv_qdt(); pv.ldb = o_.v_nk ? L : kv_row(D); pv.bsB = L * kv_row(D); pv.flags = o_.v_nk ? 0 : NPU_GF_B_KN;
      pv.C = ao_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
      pv.ind = {{4, R[0]}};
      if (mwin) pv.ind.push_back({10, WIN[2]});
      g.gemm(pv);
    } else {
      g.label(P + "softmax", layer);
      {
        VecOp v;
        v.fn = T == 1 ? NPU_V_SOFTMAX_DEC : NPU_V_SOFTMAX; v.rows = T; v.cols = 1; v.batch = Hq;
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
        v.s2 = ps_; v.dt2 = NPU_DT_F32; v.rs2 = L / 32 * 4; v.bs2 = G * T * L / 32 * 4;
        v.ind = {{3, R[0]}};
        g.vec(v);
        GemmOp pv;
        pv.batch = Hq; pv.bdiv = G; pv.M = T; pv.N = D; pv.K = 1;
        pv.A = p8_; pv.dtA = NPU_DT_I8; pv.lda = L; pv.bsA = T * L;
        pv.SA = ps_; pv.ldsa = L / 32 * 4; pv.bsSA = T * L / 32 * 4; pv.dtS = NPU_DT_F32;
        pv.B = vc; pv.dtB = kv_qdt(); pv.ldb = o_.v_nk ? L : kv_row(D); pv.bsB = L * kv_row(D); pv.flags = o_.v_nk ? 0 : NPU_GF_B_KN;
        pv.C = ao_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
        pv.ind = {{4, R[0]}};
        g.gemm(pv);
      } else {
        GemmOp pv;
        pv.batch = Hq; pv.bdiv = G; pv.M = T; pv.N = D; pv.K = 1;
        pv.A = S_; pv.dtA = NPU_DT_F32; pv.lda = L * 4; pv.bsA = T * L * 4;
        pv.B = vc; pv.dtB = kv_dt(); pv.ldb = D * kv_bytes(); pv.bsB = L * D * kv_bytes(); pv.flags = NPU_GF_B_KN;
        pv.C = ao_ + r0 * Hq * D; pv.dtC = NPU_DT_F32; pv.ldc = Hq * D * 4; pv.bsC = D * 4;
        pv.ind = {{4, R[0]}};
        g.gemm(pv);
      }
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
  // kv_rot: the attention output is in the rotated basis (P V' = (P V) H): rotate back, o = o' H
  const float *osrc = ao_;
  if (o_.kv_rot) {
    g.label(P + "kv_rot", layer);
    GemmOp r;
    r.M = M * Hq; r.N = D; r.K = D;
    r.A = ao_; r.lda = D * 4; r.B = had_; r.ldb = D * 4; r.C = ar_; r.ldc = D * 4;
    g.gemm(r);
    osrc = ar_;
  }
  // output gate: o * sigmoid(gate), then o_proj (+ residual via GEMM accumulate)
  g.label(P + "gate", layer);
  Act ga;
  {
    VecOp v;
    v.rows = Hq; v.cols = D; v.batch = M;
    v.s0 = osrc; v.rs0 = D * 4; v.bs0 = Hq * D * 4;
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
                     const std::vector<int> &st_regs, bool inplace, bool bat, bool slot0) {
  const int64_t H = c.H, C = c.C, Hk = c.Hk, Hv = c.Hv, Dk = c.Dk, Dv = c.Dv, vd = Hv * Dv;
  const int64_t Wdn = w.d.in.N, pk = pack_stride(), rep = Hv / Hk;
  const bool qi = w.d.in.is_int();
  const int layer = g.layer();
  g.label("dn.norm", layer);
  Act a = norm_act(g, h_, H * 4, M, w.in_norm, qi);
  g.label("dn.in_proj", layer);
  linear(g, w.d.in, M, a, proj_, Wdn * 4, false);
  // causal depthwise conv (kernel 4) over [3 state rows | T new rows] + SiLU
  g.label("dn.conv", layer);
  // batched T=1 step over consecutive sequences: one descriptor per op (window stride = per-sequence block)
  const int64_t wseq = win_layer_ * c.n_dn;
  const bool pw = T > TD_;  // prefill chunk: the shared window (one sequence)
  if (pw && (bat || ss.size() != 1)) throw std::runtime_error("steps of more than TD rows: one sequence");
  // a verify step of consecutive sequences: the same three descriptors for all of them (batch = sequences, window
  // stride = per-sequence block); before: three per sequence (96 of a 32-sequence step's ~170 per DeltaNet layer)
  bool seqb = !bat && !pw && ss.size() > 1;
  for (size_t b = 1; seqb && b < ss.size(); b++) seqb = ss[b]->idx == ss[0]->idx + (int)b;
  // NPU_CAPS_LDOFF: the T rows of a window in one pass, one row per sequence (CONVT_T: the 3 + T window rows and the 4
  // weight rows read once; CONV2 + CONV2_SILU read 4 window rows and 4 weight rows per output row), then SILU in place
  static const bool ldoff = (npurt::caps() & NPU_CAPS_LDOFF) && !(getenv("NL_NO_LDOFF") && atoi(getenv("NL_NO_LDOFF")));
  const bool convt = ldoff && !pw && T <= 8;
  // a deferred verify step reads the conv output only in its q / k L2 norms and v beta: they apply the SiLU as they load
  // (bit-identical), which saves its pass over the T rows (8 KB per (sequence, head) pair and layer at T = 4;
  // NL_NO_SILU_LATE=1: the pass)
  static const bool silu_late_ok = !(getenv("NL_NO_SILU_LATE") && atoi(getenv("NL_NO_SILU_LATE")));
  silu_late_ = silu_late_ok && convt && !o_.gdn_vxu && !inplace && deferred(T);
  auto conv_rows = [&](float *win, int64_t rsw, int64_t rows, float *out, int64_t rso) {
    VecOp v;
    v.fn = NPU_V_CONVT_1 + (uint32_t)(T - 1); v.rows = rows; v.cols = C;
    v.s0 = win; v.rs0 = rsw;
    v.s1 = w.d.convw; v.rs1 = 0;
    v.d = out; v.rsD = rso;
    g.vec(v);
    if (silu_late_) return;
    VecOp sl;
    sl.fn = NPU_V_SILU; sl.rows = rows * T; sl.cols = C;
    sl.s0 = out; sl.rs0 = C * 4;
    sl.d = out; sl.rsD = C * 4;
    g.vec(sl);
  };
  if (seqb) {
    float *win = ss[0]->win + di * win_layer_ / 4;
    const int64_t B = (int64_t)ss.size();
    VecOp cp;  // the step's T rows of every sequence into its window rows [3, 3 + T)
    cp.fn = NPU_V_COPY; cp.rows = T; cp.cols = C; cp.batch = B;
    cp.s0 = proj_; cp.rs0 = Wdn * 4; cp.bs0 = T * Wdn * 4;
    cp.d = win + 3 * C; cp.rsD = C * 4; cp.bsD = wseq;
    g.vec(cp);
    if (convt) conv_rows(win, wseq, B, conv_, T * C * 4);
  }
  if (seqb && !convt) {
    float *win = ss[0]->win + di * win_layer_ / 4;
    const int64_t B = (int64_t)ss.size();
    VecOp v;
    v.fn = NPU_V_CONV2; v.rows = T; v.cols = 2 * C; v.batch = B;
    v.s0 = win; v.rs0 = C * 4; v.bs0 = wseq;
    v.s1 = w.d.convw; v.rs1 = 0; v.bs1 = 0;
    v.d = conv_; v.rsD = C * 4; v.bsD = T * C * 4;
    g.vec(v);
    v.fn = NPU_V_CONV2_SILU;
    v.s0 = win + 2 * C; v.s1 = w.d.convw + 2 * C;
    v.s2 = conv_; v.rs2 = C * 4; v.bs2 = T * C * 4;
    g.vec(v);
  }
  const size_t nconv = seqb ? 0 : bat ? 1 : ss.size();
  for (size_t b = 0; b < nconv; b++) {
    float *win = pw ? reinterpret_cast<float *>(pwin_ + di * pwin_layer_) : ss[b]->win + di * win_layer_ / 4;
    float *out = conv_ + (int64_t)b * T * C;
    const int64_t R = bat ? (int64_t)ss.size() : T, rsw = bat ? wseq : C * 4;
    g.copy2d(R, C * 4, proj_ + (int64_t)b * T * Wdn, win + 3 * C, Wdn * 4, rsw);
    if (convt) {  // batched decode (T = 1): one row per sequence too
      conv_rows(win, bat ? wseq : C * 4, bat ? R : 1, out, bat ? C * 4 : T * C * 4);
      continue;
    }
    VecOp v;
    v.fn = NPU_V_CONV2; v.rows = R; v.cols = 2 * C;
    v.s0 = win; v.rs0 = rsw;
    v.s1 = w.d.convw; v.rs1 = 0;
    v.d = out; v.rsD = C * 4;
    g.vec(v);
    v.fn = NPU_V_CONV2_SILU;
    v.s0 = win + 2 * C; v.s1 = w.d.convw + 2 * C;
    v.s2 = out; v.rs2 = C * 4;
    g.vec(v);
  }
  const bool vx = o_.gdn_vxu;
  // deferred verify (T <= TD_, any number of sequences): chunked, no per-token state slots, fix-up after acceptance
  const bool defer = !vx && !inplace && deferred(T);
  bool chunked = defer;
  if (defer) emit_dn_defer(g, w, di, T, ss);
  else {
    float *pkb = pack_;
    // pack per (token, v-head).  MXU mapping: [k | q | pad] (+ per-head scalars sc_ = [g, beta, k.q, -]);
    // fused-VXU mapping: [g | k | beta | q] (both l2-normalised)
    g.label("dn.qk_l2norm", layer);
    for (int which = 0; which < 2; which++)
      for (int64_t r = 0; r < rep; r++) {
        VecOp v;
        v.fn = NPU_V_L2NORM; v.rows = Hk; v.cols = Dk; v.batch = M;
        v.s0 = conv_ + (which ? Hk * Dk : 0); v.rs0 = Dk * 4; v.bs0 = C * 4;
        int64_t off = vx ? (which ? 1 : Dk + 2) : (which ? 0 : Dk);
        v.d = pkb + r * pk + off; v.rsD = rep * pk * 4; v.bsD = Hv * pk * 4;
        v.imm0 = 1e-6f;
        g.vec(v);
      }
    chunked = !vx && T > 1 && inplace && ss.size() == 1;
    g.label("dn.gates", layer);
    {
      VecOp v;
      v.fn = NPU_V_GDN_GATE; v.rows = Hv; v.cols = 2 * Hv; v.batch = M;
      v.s0 = proj_ + C + vd; v.rs0 = 4; v.bs0 = Wdn * 4;
      v.s1 = w.d.gate; v.rs1 = 4; v.bs1 = 0;
      if (vx) {
        v.d = pack_; v.rsD = pk * 4; v.bsD = Hv * pk * 4;
        v.s2 = pack_ + Dk + 1; v.rs2 = pk * 4; v.bs2 = Hv * pk * 4;
      } else if (chunked) {
        // log-decay and beta token-major [T][gamma | beta] (all heads in one row), then an
        // identity GEMM transposes them to head-major gam_ / bet_ [Hv][Tmax] (bet_ follows gam_)
        v.fn = NPU_V_GDN_GATE_ROWS_LOG; v.rows = M; v.cols = 2 * Hv; v.batch = 1;
        v.s0 = proj_ + C + vd; v.rs0 = Wdn * 4; v.bs0 = 0;
        v.s1 = w.d.gate; v.rs1 = 0; v.bs1 = 0;
        v.d = gtmp_; v.rsD = 2 * Hv * 4; v.bsD = 0;
        g.vec(v);
        GemmOp tr;
        tr.M = 2 * Hv; tr.N = M; tr.K = 2 * Hv;
        tr.A = ident_; tr.lda = Dk * 4;
        tr.B = gtmp_; tr.ldb = 2 * Hv * 4;
        tr.C = gam_; tr.ldc = Tmax_ * 4;
        g.gemm(tr);
      } else {
        // decay and beta of every head of a token in one lane-parallel row ([M][g | beta]), then an identity GEMM
        // writes them into the per-(token, head) records sc_ = [g, beta, k.q, -] (C rows 16 B apart; exact).  The
        // per-head GDN_GATE ran one single-lane row of ~60 dependent uops per head (board: ~490 cycles each).
        v.fn = NPU_V_GDN_GATE_ROWS; v.rows = M; v.cols = 2 * Hv; v.batch = 1;
        v.s0 = proj_ + C + vd; v.rs0 = Wdn * 4; v.bs0 = 0;
        v.s1 = w.d.gate; v.rs1 = 0; v.bs1 = 0;
        v.d = gtmp_; v.rsD = 2 * Hv * 4; v.bsD = 0;
        g.vec(v);
        GemmOp tr;  // per token: C[h][j] = sum_k I[h][k] G[j][k], B = G (N x K, K contiguous)
        tr.batch = M; tr.M = Hv; tr.N = 2; tr.K = Hv;
        tr.A = ident_; tr.lda = Dk * 4; tr.bsA = 0;
        tr.B = gtmp_; tr.ldb = Hv * 4; tr.bsB = 2 * Hv * 4;
        tr.C = sc_; tr.ldc = 16; tr.bsC = Hv * 16;
        g.gemm(tr);
      }
      if (vx) g.vec(v);
      if (!vx && !chunked) {  // k.q per (token, head)
        VecOp u;
        u.fn = NPU_V_RDOT; u.rows = M * Hv; u.cols = Dk;
        u.s0 = pack_; u.rs0 = pk * 4; u.s1 = pack_ + Dk; u.rs1 = pk * 4;
        u.d = sc_ + 2; u.rsD = 16;
        g.vec(u);
      }
    }
    const float qscale = 1.f / std::sqrt((float)Dk);
    g.label("dn.recur", layer);
    if (bat && !vx) {
      // all sequences at slot 0, T = 1: batch = (sequence, head) everywhere
      const int64_t B = (int64_t)ss.size();
      float *S = dn_addr(ss[0]->idx, 0, di);
      // the per-head decay g (gate records sc_[b][h][0], 16 B apart) is folded into the state GEMMs:
      // [u;p] = g * ([k;q] S) (alpha per batch) and S = g * S + k delta^T (beta per batch); no separate S *= g pass
      GemmOp up;
      up.batch = B * Hv; up.M = 2; up.K = Dk; up.N = Dv;
      up.A = pack_; up.lda = Dk * 4; up.bsA = pk * 4;
      up.B = S; up.dtB = sdt(); up.ldb = Dv * sb(); up.bsB = Dk * Dv * sb(); up.flags = NPU_GF_B_KN | NPU_GF_ALPHA_VEC;
      up.svec = sc_; up.sstride = 16;
      up.C = up_; up.ldc = Dv * 4; up.bsC = 2 * Dv * 4;
      g.gemm(up);
      VecOp d;
      d.fn = NPU_V_GDN_DELTA_OUT; d.rows = Hv; d.cols = 2 * Dv; d.batch = B;
      d.s0 = up_; d.rs0 = 2 * Dv * 4; d.bs0 = Hv * 2 * Dv * 4;
      d.s1 = conv_ + 2 * Hk * Dk; d.rs1 = Dv * 4; d.bs1 = C * 4;
      d.s2 = sc_ + 1; d.rs2 = 16; d.cs2 = 1; d.bs2 = Hv * 16;
      d.d = do_; d.rsD = 2 * Dv * 4; d.bsD = Hv * 2 * Dv * 4;
      d.imm0 = qscale;
      g.vec(d);
      GemmOp r1;
      r1.batch = B * Hv; r1.M = Dk; r1.K = 1; r1.N = Dv;
      r1.A = pack_; r1.lda = 4; r1.bsA = pk * 4;
      r1.B = do_; r1.ldb = Dv * 4; r1.bsB = 2 * Dv * 4; r1.flags = NPU_GF_B_KN | NPU_GF_ACCUM | NPU_GF_BETA_VEC;
      r1.svec = sc_; r1.sstride = 16;
      r1.C = S; r1.dtC = sdt(); r1.ldc = Dv * sb(); r1.bsC = Dk * Dv * sb();
      g.gemm(r1);
    }
    for (size_t b = 0; b < (bat && !vx ? 0 : ss.size()); b++) {
      Seq &s = *ss[b];
      auto slot_addr = [&](int j) { return dn_addr(s.idx, j, di); };
      if (rtab_emit_) {  // shared register bank: this sequence's state slot in this layer
        g.label("dn.regs", layer);
        g.loadr(st_regs[b], stab_ + (int64_t)b * std::max(1, c.n_dn) + di);
        g.label("dn.recur", layer);
      }
      if (vx) {  // one fused VXU descriptor per (sequence, token); o overwrites v in conv_
        for (int t = 0; t < T; t++) {
          const int64_t m = (int64_t)b * T + t;
          VecOp v;
          v.fn = NPU_V_GDN_STEP; v.rows = Dv; v.cols = pk; v.batch = Hv;
          v.s0 = t == 0 ? slot_addr(0) : slot_addr(inplace ? 0 : t - 1);
          v.rs0 = (Dk + 1) * 4; v.bs0 = Dv * (Dk + 1) * 4;
          v.d = slot_addr(inplace ? 0 : t); v.rsD = v.rs0; v.bsD = v.bs0;
          v.s1 = pack_ + m * Hv * pk; v.rs1 = 0; v.bs1 = pk * 4;
          v.s2 = conv_ + m * C + 2 * Hk * Dk; v.rs2 = 4; v.cs2 = 0; v.bs2 = Dv * 4;
          v.imm0 = qscale;
          if (t == 0) v.ind = {{6, st_regs[b]}};
          g.vec(v);
        }
      } else if (!chunked) {
        // per token, all heads batched; state S [Hv][Dk][Dv]:
        //   S = g*S (VXU) ; [u;p] = [k;q] S (FP32 GEMM) ; delta = beta(v-u), o = s(p + (k.q) delta) (VXU) ;
        //   S += k delta^T (FP32 GEMM, K = 1, accumulate)
        for (int t = 0; t < T; t++) {
          const int64_t m = (int64_t)b * T + t;
          float *src = t == 0 ? slot_addr(0) : slot_addr(inplace ? 0 : t - 1);
          float *dst = slot_addr(inplace ? 0 : t);
          // decode with the state already in slot 0 (src == dst): fold the decay into the GEMMs as in the batched
          // path; otherwise S_dst = g * S_src also moves the state between slots (src may come from a P-register)
          const bool fold = T == 1 && inplace && slot0;
          if (!fold) {
            VecOp v;  // one row of Dk*Dv elements per head (full 256-lane chunks)
            v.fn = NPU_V_MUL; v.rows = 1; v.cols = Dk * Dv; v.batch = Hv;
            v.s0 = src; v.dt0 = sdt(); v.rs0 = 0; v.bs0 = Dk * Dv * sb();
            v.s1 = sc_ + m * Hv * 4; v.rs1 = 0; v.cs1 = 0; v.bs1 = 16;
            v.d = dst; v.dtD = sdt(); v.rsD = 0; v.bsD = Dk * Dv * sb();
            if (t == 0) v.ind = {{6, st_regs[b]}};
            g.vec(v);
          }
          GemmOp up;
          up.batch = Hv; up.M = 2; up.K = Dk; up.N = Dv;
          up.A = pack_ + m * Hv * pk; up.lda = Dk * 4; up.bsA = pk * 4;
          up.B = dst; up.dtB = sdt(); up.ldb = Dv * sb(); up.bsB = Dk * Dv * sb(); up.flags = NPU_GF_B_KN;
          up.C = up_; up.ldc = Dv * 4; up.bsC = 2 * Dv * 4;
          if (fold) { up.flags |= NPU_GF_ALPHA_VEC; up.svec = sc_ + m * Hv * 4; up.sstride = 16; }
          g.gemm(up);
          VecOp d;
          d.fn = NPU_V_GDN_DELTA_OUT; d.rows = Hv; d.cols = 2 * Dv;
          d.s0 = up_; d.rs0 = 2 * Dv * 4;
          d.s1 = conv_ + m * C + 2 * Hk * Dk; d.rs1 = Dv * 4;
          d.s2 = sc_ + m * Hv * 4 + 1; d.rs2 = 16; d.cs2 = 1;
          d.d = do_ + m * Hv * 2 * Dv; d.rsD = 2 * Dv * 4;
          d.imm0 = qscale;
          g.vec(d);
          GemmOp r1;
          r1.batch = Hv; r1.M = Dk; r1.K = 1; r1.N = Dv;
          r1.A = pack_ + m * Hv * pk; r1.lda = 4; r1.bsA = pk * 4;
          r1.B = do_ + m * Hv * 2 * Dv; r1.ldb = Dv * 4; r1.bsB = 2 * Dv * 4; r1.flags = NPU_GF_B_KN | NPU_GF_ACCUM;
          r1.C = dst; r1.dtC = sdt(); r1.ldc = Dv * sb(); r1.bsC = Dk * Dv * sb(); r1.beta = 1.f;
          if (fold) { r1.flags |= NPU_GF_BETA_VEC; r1.svec = sc_ + m * Hv * 4; r1.sstride = 16; }
          g.gemm(r1);
        }
      } else {
        emit_dn_chunked(g, di, T, s, st_regs[b], pkb, false, (int64_t)b * T);
      }
      if (!rtab_emit_) {
        g.label("dn.regs", layer);
        g.addr(st_regs[b], dn_layer_);  // next DeltaNet layer
        g.label("dn.recur", layer);
      }
    }
  }
  g.label("dn.out_norm", layer);
  {
    VecOp v;
    v.fn = NPU_V_RMSNORM_GATED; v.rows = Hv; v.cols = Dv; v.batch = M;
    if (vx) { v.s0 = conv_ + 2 * Hk * Dk; v.rs0 = Dv * 4; v.bs0 = C * 4; }
    else if (chunked) { v.s0 = och_; v.rs0 = OR_ * Dv * 4; v.bs0 = Dv * 4; }
    else { v.s0 = do_ + Dv; v.rs0 = 2 * Dv * 4; v.bs0 = Hv * 2 * Dv * 4; }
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


// The DeltaNet state update S += (k * d)^T V' contracts over the tokens, the row index of both operands: with
// NPU_GF_A_KM the GEMM reads k * d (rows = tokens) as its A operand stored K x M; NPUs without it transpose k * d
// through an identity GEMM first (one FP32 MXU step per head_dim element: 1,024 cycles per (sequence, head) on the
// headline MXU).  NL_NO_AKM=1 forces the transpose.
static bool use_akm() {
  static const char *e = getenv("NL_NO_AKM");
  static const bool v = (npurt::caps() & NPU_CAPS_AKM) && !(e && atoi(e));
  return v;
}

// Deferred verify of B sequences x T tokens, every op batched over the B x Hv (sequence, head) pairs: the chunked WY
// form of emit_dn_chunked (one chunk of TD_ rows, rows T..TD_-1 padding that only feeds discarded outputs) on
// per-(sequence, head) blocks [B Hv][TD][.], so the descriptor count does not grow with B; the token-major inputs
// (conv rows, gates) are moved into the blocks and the output back by min(B, TD) descriptors each.  Same arithmetic
// as emit_dn_chunked op by op (the inverse's diagonal blocks are stored with row stride TD instead of Hv TD).
// The state of sequence b is read in place (slot 0, consecutive sequences); the fix-up data stays in the layer's
// packL_ / dmL_ / ecL_ / uL_ blocks for fixup_graph.
void Qwen35::emit_dn_defer(Graph &g, const LayerW &w, int di, int T, const std::vector<Seq *> &ss) {
  const int64_t B = (int64_t)ss.size(), Hv = c.Hv, Hk = c.Hk, Dk = c.Dk, Dv = c.Dv, C = c.C, TD = TD_;
  const int64_t pk = pack_stride(), rep = Hv / Hk, vd = Hv * Dv, Wdn = w.d.in.N, M = B * T, NBH = B * Hv;
  const int64_t s0 = ss[0]->idx, ns = o_.max_seqs;
  // the chunk's Dk / Dv-wide products and the VXU chains run over the T real rows (and T chain steps): rows and chain
  // steps past T only add fma(0, x) terms to real rows (M^-1 and the masks are lower triangular), so the T-row form is
  // bit-identical; the TD x TD factors (mask, M, its inverse) keep the padded size (entries never written stay 0 /
  // finite).  The chain traffic falls as (T / TD)^2: every chain step streams all (sequence, head) pairs
  const int64_t TR = T;
  // NL_DN_V1=1: the earlier form (U, W and the output product as VXU MUL + RANK1 chains, dot products as RDOT chains)
  static const bool dn_v1 = getenv("NL_DN_V1") && atoi(getenv("NL_DN_V1")) != 0;
  if (dn_v1 && o_.dn_lazy) throw std::runtime_error("NL_DN_V1 and --dn-lazy");
  for (int64_t b = 1; b < B; b++)
    if (ss[(size_t)b]->idx != s0 + b) throw std::runtime_error("deferred verify: consecutive sequences");
  const int layer = g.layer();
  const float qscale = 1.f / std::sqrt((float)Dk);
  // this layer's fix-up blocks for sequences s0.. (layout [layer][sequence][head][...])
  float *pB = packL_ + ((int64_t)di * ns + s0) * Hv * TD * pk;
  float *dm = dmL_ + ((int64_t)di * ns + s0) * Hv * TD * TD;
  float *ecum = ecL_ + ((int64_t)di * ns + s0) * Hv * TD;
  const int npd = lazy_emit_;  // --dn-lazy: pending updates to correct with; this step's V' after theirs
  const bool corr = npd > 0;
  float *uL0 = uL_ + ((int64_t)di * ns + s0) * Hv * uPS_;  // the pending steps' V' (rows j T)
  float *uu = uL0 + (int64_t)npd * T * Dv;
  const int64_t ups = uPS_, PQ = PQ_, R = lazyR_, CCS = std::max<int64_t>(1, R - 1) * TD, PR = (int64_t)npd * T;
  float *S0 = dn_addr((int)s0, 0, di);
  const bool per_b = B <= TD;  // token-major <-> block moves: one descriptor per sequence or per chunk row
  auto vec = [&](uint32_t fn, int64_t rows, int64_t cols, int64_t batch, const void *a, int64_t rsa, int64_t bsa,
                 const void *b2, int64_t rsb, int64_t csb, int64_t bsb, void *d, int64_t rsd, int64_t bsd) {
    VecOp v;
    v.fn = fn; v.rows = rows; v.cols = cols; v.batch = batch;
    v.s0 = a; v.rs0 = rsa; v.bs0 = bsa;
    if (b2) { v.s1 = b2; v.rs1 = rsb; v.cs1 = csb; v.bs1 = bsb; }
    v.d = d; v.rsD = rsd; v.bsD = bsd;
    g.vec(v);
  };
  auto gemm = [&](int64_t Mr, int64_t N, int64_t K, const void *A, int64_t lda, int64_t bsA, const void *Bp, int64_t ldb,
                  int64_t bsB, bool kn, void *Cp, int64_t ldc, int64_t bsC, float alpha, bool acc, int64_t batch,
                  int dtB = NPU_DT_F32) {
    GemmOp o;
    o.batch = batch; o.M = Mr; o.N = N; o.K = K;
    o.A = A; o.lda = lda; o.bsA = bsA; o.B = Bp; o.ldb = ldb; o.bsB = bsB; o.flags = kn ? NPU_GF_B_KN : 0;
    o.C = Cp; o.ldc = ldc; o.bsC = bsC; o.alpha = alpha; o.dtB = dtB;
    if (acc) { o.flags |= NPU_GF_ACCUM; o.beta = 1.f; }
    g.gemm(o);
  };
  // C[i][:] = sum_j A[i][j] B[j][:] for the chunk's TD x TD factors on the VXU: a MUL then TD - 1 RANK1 passes
  // (per-row scalar A[:, j] times row j of B), batched over all (sequence, head) pairs -- one FP32 MXU step per j
  // for a TD-row GEMM costs ~130 cycles per pair; this is the MXU's fma chain over j exactly (bit-identical)
  auto small_mm = [&](const float *A, int64_t rsA, int64_t bsA, const float *Bm, int64_t bsB, float *Cm, int64_t rsC,
                      int64_t bsC, int64_t cols, bool = false) {
    for (int64_t j = 0; j < TR; j++) {
      VecOp v;
      v.rows = TR; v.cols = cols; v.batch = NBH;
      if (j == 0) {
        v.fn = NPU_V_MUL;
        v.s0 = A; v.rs0 = rsA * 4; v.cs0 = 0; v.bs0 = bsA * 4;
        v.s1 = Bm; v.rs1 = 0; v.cs1 = 1; v.bs1 = bsB * 4;
      } else {
        v.fn = NPU_V_RANK1;
        v.s0 = Cm; v.rs0 = rsC * 4; v.bs0 = bsC * 4; v.imm0 = 1.f;
        v.s1 = A + j; v.rs1 = rsA * 4; v.cs1 = 0; v.bs1 = bsA * 4;
        v.s2 = Bm + j * cols; v.rs2 = 0; v.cs2 = 1; v.bs2 = bsB * 4;
      }
      v.d = Cm; v.rsD = rsC * 4; v.bsD = bsC * 4;
      g.vec(v);
    }
  };
  // l2-normalised k / q of every (sequence, head, chunk row) into pB = [B Hv][TD][k | q | pad]
  g.label("dn.qk_l2norm", layer);
  // q has no reader but the chunk's A operand [k beta ; q] and q e (the fix-up reads only k): the norm writes it there,
  // which saves a copy per pair (NL_NO_QDIRECT=1: into pB and copied; NL_DN_V1 reads it from pB)
  static const bool qdirect = !dn_v1 && !(getenv("NL_NO_QDIRECT") && atoi(getenv("NL_NO_QDIRECT")));
  // with the SiLU in the norm and Dk <= one chunk: one pass, and both heads of a pair of v-heads sharing the k-head
  // written by one descriptor (out0, out1): each q / k element read once, its SiLU computed once (L2NORM_SILU2)
  static const bool two = !(getenv("NL_NO_L2TWO") && atoi(getenv("NL_NO_L2TWO")));
  const bool l2two = silu_late_ && two && Dk <= NPU_VCHUNK;
  struct Dst { float *p; int64_t rs, bs; };
  auto dest = [&](int which, int64_t r, int64_t x) -> Dst {
    if (qdirect && which == 0)  // q straight into the dot-product GEMM's A rows [TD, TD + T) of each pair
      return {aqB_ + ((per_b ? x * Hv : 0) + r) * 2 * TD * Dk + (TD + (per_b ? 0 : x)) * Dk, rep * 2 * TD * Dk * 4,
              (per_b ? Dk : Hv * 2 * TD * Dk) * 4};
    return {pB + ((per_b ? x * Hv : 0) + r) * TD * pk + (per_b ? 0 : x) * pk + (which ? 0 : Dk), rep * TD * pk * 4,
            (per_b ? pk : Hv * TD * pk) * 4};
  };
  for (int which = 0; which < 2; which++)
    for (int64_t r = 0; r < rep; r += l2two ? 2 : 1)
      for (int64_t x = 0; x < (per_b ? B : TR); x++) {
        VecOp v;  // rows: the Hk k-heads (pack head hk rep + r)
        v.fn = l2two ? NPU_V_L2NORM_SILU2 : silu_late_ ? NPU_V_L2NORM_SILU : NPU_V_L2NORM;
        v.rows = Hk; v.cols = Dk; v.batch = per_b ? TR : B;
        v.s0 = conv_ + (per_b ? x * T : x) * C + (which ? Hk * Dk : 0); v.rs0 = Dk * 4;
        v.bs0 = (per_b ? C : T * C) * 4;
        const Dst d0 = dest(which, r, x);
        v.d = d0.p; v.rsD = d0.rs; v.bsD = d0.bs;
        if (l2two && r + 1 < rep) {
          const Dst d1 = dest(which, r + 1, x);
          v.s2 = d1.p; v.rs2 = d1.rs; v.bs2 = d1.bs;
        }
        v.imm0 = 1e-6f;
        g.vec(v);
      }
  // gates: [log-decay | beta] per token, then per sequence an identity GEMM each into gamB_ / betB_ [B][Hv][TD]
  g.label("dn.gates", layer);
  {
    VecOp v;
    v.fn = NPU_V_GDN_GATE_ROWS_LOG; v.rows = M; v.cols = 2 * Hv; v.batch = 1;
    v.s0 = proj_ + C + vd; v.rs0 = Wdn * 4; v.bs0 = 0;
    v.s1 = w.d.gate; v.rs1 = 0; v.bs1 = 0;
    v.d = gtmp_; v.rsD = 2 * Hv * 4; v.bsD = 0;
    g.vec(v);
    for (int part = 0; part < 2; part++)
      gemm(Hv, TD, 2 * Hv, ident_ + part * Hv * Dk, Dk * 4, 0, gtmp_, 2 * Hv * 4, T * 2 * Hv * 4, false,
           part ? betB_ : gamB_, TD * 4, Hv * TD * 4, 1.f, false, B);
  }
  g.label("dn.chunk", layer);
  vec(NPU_V_CUMSUM, Hv, TD, B, gamB_, TD * 4, Hv * TD * 4, nullptr, 0, 0, 0, cumB_, TD * 4, Hv * TD * 4);
  if (dn_v1) {
    vec(NPU_V_EXP, Hv, TD, B, cumB_, TD * 4, Hv * TD * 4, nullptr, 0, 0, 0, ecum, TD * 4, Hv * TD * 4);
    VecOp m;
    m.fn = NPU_V_DECAY_MASK; m.rows = TD; m.cols = TD; m.batch = NBH;
    m.s0 = cumB_; m.rs0 = 4; m.cs0 = 0; m.bs0 = TD * 4;
    m.s1 = cumB_; m.rs1 = 0; m.cs1 = 1; m.bs1 = TD * 4;
    m.d = dm; m.rsD = TD * 4; m.bsD = TD * TD * 4;
    g.vec(m);
  } else {
    // The T x T factors cost per row, whatever the lanes (a row's uops run one after another: at 1,024 pairs a decay
    // mask of 97 cycles per row, an inverse of 14 small GEMM entries per pair).  exp as one long row of all pairs;
    // D[i, j] = D[i - 1, j] g_i, one short row per pair (rounding-level from exp(cum_i - cum_j))
    vec(NPU_V_EXP, 1, NBH * TD, 1, cumB_, 0, 0, nullptr, 0, 0, 0, ecum, 0, 0);
    vec(NPU_V_EXP, 1, NBH * TD, 1, gamB_, 0, 0, nullptr, 0, 0, 0, gB_, 0, 0);
    for (int64_t i = 0; i < TR; i++) {
      VecOp m;
      m.fn = NPU_V_DECAY_STEP; m.rows = 1; m.cols = TR; m.batch = NBH;
      if (i) {
        m.s0 = dm + (i - 1) * TD; m.rs0 = 0; m.bs0 = TD * TD * 4;
        m.s1 = gB_ + i; m.rs1 = 0; m.cs1 = 0; m.bs1 = TD * 4;
      }
      m.d = dm + i * TD; m.rsD = 0; m.bsD = TD * TD * 4;
      m.imm0 = (float)i;
      g.vec(m);
    }
  }
  // k beta, v beta (v from the token-major conv rows), k beta exp(cum)
  if (dn_v1) vec(NPU_V_MUL, TR, Dk, NBH, pB, pk * 4, TD * pk * 4, betB_, 4, 0, TD * 4, kbB_, Dk * 4, TD * Dk * 4);
  for (int64_t x = 0; x < (per_b ? B : TR); x++) {
    VecOp v;
    v.fn = silu_late_ ? NPU_V_SILU_MUL : NPU_V_MUL; v.cols = Dv;
    if (per_b) {  // sequence x: rows = chunk rows, batch = heads
      v.rows = TR; v.batch = Hv;
      v.s0 = conv_ + x * T * C + 2 * Hk * Dk; v.rs0 = C * 4; v.bs0 = Dv * 4;
      v.s1 = betB_ + x * Hv * TD; v.rs1 = 4; v.cs1 = 0; v.bs1 = TD * 4;
      v.d = vbB_ + x * Hv * TD * Dv; v.rsD = Dv * 4; v.bsD = TD * Dv * 4;
    } else {  // chunk row x: rows = heads, batch = sequences
      v.rows = Hv; v.batch = B;
      v.s0 = conv_ + x * C + 2 * Hk * Dk; v.rs0 = Dv * 4; v.bs0 = T * C * 4;
      v.s1 = betB_ + x; v.rs1 = TD * 4; v.cs1 = 0; v.bs1 = Hv * TD * 4;
      v.d = vbB_ + x * Dv; v.rsD = TD * Dv * 4; v.bsD = Hv * TD * Dv * 4;
    }
    g.vec(v);
  }
  if (!dn_v1) {
    // Two batched GEMMs per layer instead of VXU chains (every chain step streams all (sequence, head) pairs: at 32
    // sequences x 32 heads and T = 5 about 13 GB per verify step, five times the state itself).  Re-associated:
    //   V' = U - W S = M^-1 (v beta - (k beta e) S),   o = s (q e) S + N (v beta - (k beta e) S),
    //   N = s ((q k^T) * D) M^-1  (T x T), so the state GEMM's rows are [k beta e ; q e] (W is never formed), the
    //   chunk's dot products are one GEMM [k beta ; q] k^T and its outputs one GEMM [M^-1 ; N] (v beta - (k beta e) S).
    // Equal to the chained form up to fp32 rounding (different association).
    vec(NPU_V_MUL, TR, Dk, NBH, pB, pk * 4, TD * pk * 4, betB_, 4, 0, TD * 4, aqB_, Dk * 4, 2 * TD * Dk * 4);
    if (!qdirect)
      vec(NPU_V_COPY, TR, Dk, NBH, pB + Dk, pk * 4, TD * pk * 4, nullptr, 0, 0, 0, aqB_ + TD * Dk, Dk * 4, 2 * TD * Dk * 4);
    vec(NPU_V_MUL, TR, Dk, NBH, aqB_, Dk * 4, 2 * TD * Dk * 4, ecum, 4, 0, TD * 4, wqB_, Dk * 4, 2 * TD * Dk * 4);
    vec(NPU_V_MUL, TR, Dk, NBH, aqB_ + TD * Dk, Dk * 4, 2 * TD * Dk * 4, ecum, 4, 0, TD * 4, wqB_ + TD * Dk, Dk * 4,
        2 * TD * Dk * 4);
    // [k beta ; q] k^T: rows [0, TD) k beta k^T, rows [TD, TD + T) q k^T; with a pending update also [k beta ; q] (k d)^T
    // in columns [TD, TD + T) (the GEMM's cost is its K, not its N).  One FP32 accumulator tile per pair leaves the MXU
    // waiting on its FMA latency over K = Dk (~512 of ~800 cycles per pair); GP consecutive pairs per batch entry give
    // GP m-tiles to rotate (their cross-pair products are not used), and GP small copies take each pair's diagonal
    // block into pqB_ -- every kept element is the same fma chain (bit-identical).  It pays where the GEMM engine skips
    // the empty column groups of a narrow N (NPU_CAPS_GSKIP; headline tile's RTL: 806 -> 344 cycles per pair at a
    // 150-cycle latency), the default there; without it the engine still issues fmaLat column groups per k and tile
    // (-10.6 / +8 % at latency 150 / 1; docs/results/dn_dots_group.log).  NL_DOTS_GROUP=1 / 4 overrides
    // Grouping helps only where one pair leaves the pipeline short of row tiles: issue steps per k are tiles x
    // max(column groups, ceil(fmaLat / tiles)) (fmaLat 4); on a 4-row tile (the FPGA board) a pair already spans two
    // row tiles, the grouped GEMM issues as many steps per pair and only adds traffic (socperf_v16: +0.3 % per step)
    static const int GPe = [&] {
      if (getenv("NL_DOTS_GROUP")) return atoi(getenv("NL_DOTS_GROUP"));
      const uint64_t cp = npurt::caps();
      const int64_t mt = (int64_t)((cp >> 8) & 0xff), nt = (int64_t)((cp >> 16) & 0xff);
      if (!(cp & NPU_CAPS_GSKIP) || mt <= 0 || nt <= 0) return 1;
      auto steps = [&](int64_t rows, int64_t cols) {
        const int64_t t = (rows + mt - 1) / mt, sn = (cols + nt - 1) / nt;
        return t * std::max(sn, (4 + t - 1) / t);
      };
      // per pair: one pair (TD + TD rows of A, TD columns) against 4 pairs per entry
      return steps(2 * TD, TD) * 4 > steps(4 * 2 * TD, 4 * TD) ? 4 : 1;
    }();
    auto dots_gemm = [&](const float *Bm, int64_t ldb, int64_t nbr, int64_t ncols) {  // nbr: B rows per pair
      const int64_t GP = GPe > 1 && GPe <= 4 && NBH % GPe == 0 ? GPe : 1;  // dgB_ holds up to 4
      if (GP == 1) {
        gemm(TD + TR, ncols, Dk, aqB_, Dk * 4, 2 * TD * Dk * 4, Bm, ldb, nbr * ldb, false, pqB_, PQ * 4,
             2 * TD * PQ * 4, 1.f, false, NBH);
        return;
      }
      const int64_t Mg = GP * 2 * TD, Ng = GP * nbr, NG = NBH / GP;
      gemm(Mg, Ng, Dk, aqB_, Dk * 4, Mg * Dk * 4, Bm, ldb, GP * nbr * ldb, false, dgB_, Ng * 4, Mg * Ng * 4, 1.f, false,
           NG);
      for (int64_t q = 0; q < GP; q++)
        vec(NPU_V_COPY, TD + TR, ncols, NG, dgB_ + q * 2 * TD * Ng + q * nbr, Ng * 4, Mg * Ng * 4, nullptr, 0, 0, 0,
            pqB_ + q * 2 * TD * PQ, PQ * 4, GP * 2 * TD * PQ * 4);
    };
    if (corr) {
      const float *pkd = pkdL_ + ((int64_t)di * ns + s0) * Hv * CCS * Dk;
      vec(NPU_V_COPY, TR, Dk, NBH, pB, pk * 4, TD * pk * 4, nullptr, 0, 0, 0, kB2_, Dk * 4, R * TD * Dk * 4);
      vec(NPU_V_COPY, PR, Dk, NBH, pkd, Dk * 4, CCS * Dk * 4, nullptr, 0, 0, 0, kB2_ + TD * Dk, Dk * 4, R * TD * Dk * 4);
      dots_gemm(kB2_, Dk * 4, R * TD, TD + PR);
      // correction coefficients e_i (a_i . (k d)_j) of the state product's rows [k beta e ; q e]
      for (int part = 0; part < 2; part++)
        vec(NPU_V_MUL, TR, PR, NBH, pqB_ + part * TD * PQ + TD, PQ * 4, 2 * TD * PQ * 4, ecum, 4, 0, TD * 4,
            ccB_ + part * TD * CCS, CCS * 4, 2 * TD * CCS * 4);
    } else {
      dots_gemm(pB, pk * 4, TD, TR);
    }
    {
      VecOp v;  // -strictly_lower((k beta k^T) * D) of M = I + strictly_lower(..)
      v.fn = NPU_V_TRI_NEG; v.rows = TR; v.cols = TR; v.batch = NBH;
      v.s0 = pqB_; v.rs0 = PQ * 4; v.bs0 = 2 * TD * PQ * 4;
      v.s1 = dm; v.rs1 = TD * 4; v.bs1 = TD * TD * 4;
      v.d = bigB_; v.rsD = TD * 4; v.bsD = TD * TD * 4;
      g.vec(v);
    }
    g.label("dn.chunk_inv", layer);
    // M^-1 by a forward sweep into F's top rows: from I, X[i, :] += -L[i, j] X[j, :] for j < T, i > j (RANK1 over the
    // rows below j, X[j, :] having j + 1 columns): T (T - 1) / 2 rows per pair
    vec(NPU_V_COPY, TR, TR, NBH, ident_, Dk * 4, 0, nullptr, 0, 0, 0, fB_, TD * 4, 2 * TD * TD * 4);
    for (int64_t j = 0; j + 1 < TR; j++) {
      VecOp v;
      v.fn = NPU_V_RANK1; v.rows = TR - 1 - j; v.cols = j + 1; v.batch = NBH;
      v.s0 = fB_ + (j + 1) * TD; v.rs0 = TD * 4; v.bs0 = 2 * TD * TD * 4; v.imm0 = 1.f;
      v.s1 = bigB_ + (j + 1) * TD + j; v.rs1 = TD * 4; v.cs1 = 0; v.bs1 = TD * TD * 4;
      v.s2 = fB_ + j * TD; v.rs2 = 0; v.cs2 = 1; v.bs2 = 2 * TD * TD * 4;
      v.d = fB_ + (j + 1) * TD; v.rsD = TD * 4; v.bsD = 2 * TD * TD * 4;
      g.vec(v);
    }
    g.label("dn.chunk", layer);
    // Q = s (q k^T) * D into qkB_; F = [M^-1 ; N] with N = Q M^-1 (T x T: a short VXU chain on TD x TD data)
    vec(NPU_V_MUL, TR, TR, NBH, pqB_ + TD * PQ, PQ * 4, 2 * TD * PQ * 4, dm, TD * 4, 1, TD * TD * 4, qkB_, TD * 4,
        TD * TD * 4);
    {
      VecOp o;
      o.fn = NPU_V_AXPBY; o.rows = TR; o.cols = TR; o.batch = NBH;
      o.s0 = qkB_; o.rs0 = TD * 4; o.bs0 = TD * TD * 4;
      o.d = qkB_; o.rsD = TD * 4; o.bsD = TD * TD * 4;
      o.imm0 = qscale; o.imm1 = 0.f;
      g.vec(o);
    }
    // N = Q X, both lower triangular: row r of N sums j <= r, X[j, :] has j + 1 columns (T (T + 1) / 2 rows per pair)
    for (int64_t j = 0; j < TR; j++) {
      VecOp v;
      float *Nr = fB_ + TD * TD + j * TD;
      v.rows = TR - j; v.cols = j ? j + 1 : TR; v.batch = NBH;
      if (j == 0) {
        v.fn = NPU_V_MUL;
        v.s0 = qkB_; v.rs0 = TD * 4; v.cs0 = 0; v.bs0 = TD * TD * 4;
        v.s1 = fB_; v.rs1 = 0; v.cs1 = 1; v.bs1 = 2 * TD * TD * 4;
      } else {
        v.fn = NPU_V_RANK1;
        v.s0 = Nr; v.rs0 = TD * 4; v.bs0 = 2 * TD * TD * 4; v.imm0 = 1.f;
        v.s1 = qkB_ + j * TD + j; v.rs1 = TD * 4; v.cs1 = 0; v.bs1 = TD * TD * 4;
        v.s2 = fB_ + j * TD; v.rs2 = 0; v.cs2 = 1; v.bs2 = 2 * TD * TD * 4;
      }
      v.d = Nr; v.rsD = TD * 4; v.bsD = 2 * TD * TD * 4;
      g.vec(v);
    }
    // [k beta e ; q e] S (the state read once), t = v beta - (k beta e) S, [V' ; N t] = F t
    if (corr) {
      // S_eff = E S + (k d)^T V'_pending: [k beta e ; q e] S_eff = E ([k beta e ; q e] S) + C V'_pending
      GemmOp x;
      x.batch = NBH; x.M = 2 * TD; x.N = Dv; x.K = Dk;
      x.A = wqB_; x.lda = Dk * 4; x.bsA = 2 * TD * Dk * 4;
      x.B = S0; x.dtB = sdt(); x.ldb = Dv * sb(); x.bsB = Dk * Dv * sb(); x.flags = NPU_GF_B_KN | NPU_GF_ALPHA_VEC;
      x.C = xB_; x.ldc = Dv * 4; x.bsC = 2 * TD * Dv * 4;
      x.svec = peL_ + ((int64_t)di * ns + s0) * Hv; x.sstride = 4;
      g.gemm(x);
      gemm(TD + TR, Dv, PR, ccB_, CCS * 4, 2 * TD * CCS * 4, uL0, Dv * 4, ups * 4, true, xB_, Dv * 4, 2 * TD * Dv * 4,
           1.f, true, NBH);
    } else {
      gemm(2 * TD, Dv, Dk, wqB_, Dk * 4, 2 * TD * Dk * 4, S0, Dv * sb(), Dk * Dv * sb(), true, xB_, Dv * 4,
           2 * TD * Dv * 4, 1.f, false, NBH, sdt());
    }
    vec(NPU_V_SUB, TR, Dv, NBH, vbB_, Dv * 4, TD * Dv * 4, xB_, Dv * 4, 1, 2 * TD * Dv * 4, vbB_, Dv * 4, TD * Dv * 4);
    gemm(TD + TR, Dv, TR, fB_, TD * 4, 2 * TD * TD * 4, vbB_, Dv * 4, TD * Dv * 4, true, yB_, Dv * 4, 2 * TD * Dv * 4, 1.f,
         false, NBH);
    vec(NPU_V_COPY, TR, Dv, NBH, yB_, Dv * 4, 2 * TD * Dv * 4, nullptr, 0, 0, 0, uu, Dv * 4, ups * 4);
    {
      VecOp v;  // o = N t + s (q e) S  (NPU_V_ADD: d = s0 + imm0 s1, one rounding)
      v.fn = NPU_V_ADD; v.rows = TR; v.cols = Dv; v.batch = NBH;
      v.s0 = yB_ + TD * Dv; v.rs0 = Dv * 4; v.bs0 = 2 * TD * Dv * 4;
      v.s1 = xB_ + TD * Dv; v.rs1 = Dv * 4; v.cs1 = 1; v.bs1 = 2 * TD * Dv * 4;
      v.d = ochB_; v.rsD = Dv * 4; v.bsD = TD * Dv * 4;
      v.imm0 = qscale;
      g.vec(v);
    }
  } else {
  vec(NPU_V_MUL, TR, Dk, NBH, kbB_, Dk * 4, TD * Dk * 4, ecum, 4, 0, TD * 4, kbeB_, Dk * 4, TD * Dk * 4);
  // the chunk's TD x TD dot products a_i . k_j (a = k beta or q) on the VXU: per row i one RDOT over the TD rows of k,
  // batched over all pairs (on the GEMM engine a 4 x 4 x 128 FP32 product costs ~600 cycles per pair)
  auto dots = [&](const float *a, int64_t rsa, int64_t bsa) {
    for (int64_t i = 0; i < TR; i++) {
      VecOp v;
      v.fn = NPU_V_RDOT; v.rows = TR; v.cols = Dk; v.batch = NBH;
      v.s0 = a + i * rsa; v.rs0 = 0; v.bs0 = bsa * 4;
      v.s1 = pB; v.rs1 = pk * 4; v.cs1 = 1; v.bs1 = TD * pk * 4;
      v.d = qkB_ + i * TD; v.rsD = 4; v.bsD = TD * TD * 4;
      g.vec(v);
    }
  };
  // M = I + strictly_lower((k beta) k^T * D) in the diagonal-block layout (row stride TD, block stride TD (TD + 1))
  dots(kbB_, Dk, TD * Dk);
  {
    VecOp v;
    v.fn = NPU_V_TRI_UNIT; v.rows = TD; v.cols = TD; v.batch = NBH;
    v.s0 = qkB_; v.rs0 = TD * 4; v.bs0 = TD * TD * 4;
    v.s1 = dm; v.rs1 = TD * 4; v.bs1 = TD * TD * 4;
    v.d = bigB_; v.rsD = TD * 4; v.bsD = TD * (TD + 1) * 4;
    g.vec(v);
  }
  g.label("dn.chunk_inv", layer);
  for (int64_t sb = 1; sb < TD; sb *= 2) {
    const int64_t P = NBH * TD / (2 * sb), bs = 2 * sb * (TD + 1) * 4;
    gemm(sb, sb, sb, bigB_ + sb * TD, TD * 4, bs, bigB_, TD * 4, bs, true, xtB_, sb * 4, sb * sb * 4, 1.f, false, P);
    gemm(sb, sb, sb, bigB_ + sb * TD + sb, TD * 4, bs, xtB_, sb * 4, sb * sb * 4, true, bigB_ + sb * TD, TD * 4, bs, -1.f,
         false, P);
  }
  g.label("dn.chunk", layer);
  // U = M^-1 (v beta), W = M^-1 (k beta exp(cum))
  small_mm(bigB_, TD, TD * (TD + 1), vbB_, TD * Dv, uu, Dv, TD * Dv, Dv);
  small_mm(bigB_, TD, TD * (TD + 1), kbeB_, TD * Dk, wqB_, Dk, 2 * TD * Dk, Dk);
  // [W ; q exp(cum)] S (the state read once), V' = U - W S, o = s q exp(cum) S
  vec(NPU_V_MUL, TR, Dk, NBH, pB + Dk, pk * 4, TD * pk * 4, ecum, 4, 0, TD * 4, wqB_ + TD * Dk, Dk * 4, 2 * TD * Dk * 4);
  gemm(2 * TD, Dv, Dk, wqB_, Dk * 4, 2 * TD * Dk * 4, S0, Dv * sb(), Dk * Dv * sb(), true, xB_, Dv * 4, 2 * TD * Dv * 4, 1.f,
       false, NBH, sdt());
  vec(NPU_V_SUB, TR, Dv, NBH, uu, Dv * 4, TD * Dv * 4, xB_, Dv * 4, 1, 2 * TD * Dv * 4, uu, Dv * 4, TD * Dv * 4);
  {
    VecOp o;
    o.fn = NPU_V_AXPBY; o.rows = TR; o.cols = Dv; o.batch = NBH;
    o.s0 = xB_ + TD * Dv; o.rs0 = Dv * 4; o.bs0 = 2 * TD * Dv * 4;
    o.d = ochB_; o.rsD = Dv * 4; o.bsD = TD * Dv * 4;
    o.imm0 = qscale; o.imm1 = 0.f;
    g.vec(o);
  }
  // + ((q k^T) * D) V' (the dot products scaled by 1 / sqrt(Dk))
  dots(pB + Dk, pk, TD * pk);
  {
    VecOp o;
    o.fn = NPU_V_AXPBY; o.rows = TR; o.cols = TR; o.batch = NBH;
    o.s0 = qkB_; o.rs0 = TD * 4; o.bs0 = TD * TD * 4;
    o.d = qkB_; o.rsD = TD * 4; o.bsD = TD * TD * 4;
    o.imm0 = qscale; o.imm1 = 0.f;
    g.vec(o);
  }
  vec(NPU_V_MUL, TR, TR, NBH, qkB_, TD * 4, TD * TD * 4, dm, TD * 4, 1, TD * TD * 4, qkB_, TD * 4, TD * TD * 4);
  // o += ((q k^T) * D) V': the product into xB_'s free first TD rows, then added (as the GEMM epilogue: acc + C)
  small_mm(qkB_, TD, TD * TD, uu, TD * Dv, xB_, Dv, 2 * TD * Dv, Dv);
  {
    VecOp v;  // NPU_V_ADD: d = s0 + imm0 s1 (fma, one rounding)
    v.fn = NPU_V_ADD; v.rows = TR; v.cols = Dv; v.batch = NBH;
    v.s0 = ochB_; v.rs0 = Dv * 4; v.bs0 = TD * Dv * 4;
    v.s1 = xB_; v.rs1 = Dv * 4; v.cs1 = 1; v.bs1 = 2 * TD * Dv * 4;
    v.d = ochB_; v.rsD = Dv * 4; v.bsD = TD * Dv * 4;
    v.imm0 = 1.f;
    g.vec(v);
  }
  }
  // outputs of the T real rows back to och_ [Hv][rows][Dv] (rows b T + t) for the gated output norm
  g.label("dn.recur", layer);
  for (int64_t x = 0; x < (per_b ? B : T); x++) {
    VecOp v;
    v.fn = NPU_V_COPY; v.cols = Dv;
    if (per_b) {
      v.rows = T; v.batch = Hv;
      v.s0 = ochB_ + x * Hv * TD * Dv; v.rs0 = Dv * 4; v.bs0 = TD * Dv * 4;
      v.d = och_ + x * T * Dv; v.rsD = Dv * 4; v.bsD = OR_ * Dv * 4;
    } else {
      v.rows = Hv; v.batch = B;
      v.s0 = ochB_ + x * Dv; v.rs0 = TD * Dv * 4; v.bs0 = Hv * TD * Dv * 4;
      v.d = och_ + x * Dv; v.rsD = OR_ * Dv * 4; v.bsD = T * Dv * 4;
    }
    g.vec(v);
  }
}

// Chunked (WY / UT-transform) gated delta rule for a prefill of T tokens of one
// sequence, all heads batched in every descriptor.  T is processed as chunks
// of power-of-two sizes <= 64.  Per chunk (cum = cumsum of log-decay, D[i,j] =
// exp(cum_i - cum_j) for j <= i):
//   M = I + strictly_lower((k*beta) k^T * D);  M^-1 by blocked doubling
//   (log2(C) levels of two batched GEMMs over all 2x2 diagonal block pairs of
//   the block-diagonal [Hv*C]^2 matrix, so all heads share one stride);
//   U = M^-1 (v*beta),  W = M^-1 (k*beta*exp(cum));  V' = U - W S;
//   o = s*((q*exp(cum)) S + ((q k^T) * D) V');
//   S = exp(cum_last) S + (k*D[last,:])^T V'   (transpose via an identity GEMM).
void Qwen35::emit_dn_chunked(Graph &g, int di, int T, Seq &s, int st_reg, float *pkb, bool defer, int64_t r0) {
  const int64_t Hv = c.Hv, Dk = c.Dk, Dv = c.Dv, C = c.C, Hk = c.Hk, pk = pack_stride(), TM = Tmax_;
  const float qscale = 1.f / std::sqrt((float)Dk);
  float *S0 = dn_addr(s.idx, 0, di);  // slot 0
  // deferred verify: this (layer, sequence)'s copies of everything the post-acceptance fix-up needs; r0: the
  // sequence's first row in the step's M-row buffers (gates gam_ / bet_ columns, pack, conv, output och_)
  const int64_t fb = ((int64_t)di * o_.max_seqs + s.idx) * Hv;
  float *dm = defer ? dmL_ + fb * TD_ * TD_ : dm_;
  float *ecum = defer ? ecL_ + fb * TD_ : ecum_;
  float *uu = defer ? uL_ + fb * TD_ * Dv : u_;
  const int64_t DR = defer ? TD_ : TM, DH = DR * DR, EH = defer ? TD_ : TM, UH = (defer ? TD_ : TM) * Dv;
  int t0 = 0;
  bool first = true;
  while (t0 < T) {
    int Cn = 1;
    while (Cn * 2 <= std::min(64, T - t0)) Cn *= 2;
    if (defer) Cn = (int)TD_;  // one chunk (T <= TD_; rows T..TD_-1 are padding)
    const int64_t NB = Hv * Cn;
    const float *kp = pkb + (r0 + t0) * Hv * pk, *qp = kp + Dk;
    const std::vector<Ind> rd = first ? std::vector<Ind>{{10, st_reg}} : std::vector<Ind>{};
    auto vec_mul = [&](const void *s0, int64_t rs0, int64_t bs0, const void *s1, int64_t rs1, int64_t cs1, int64_t bs1,
                       void *d, int64_t rsD, int64_t bsD, int64_t rows, int64_t cols) {
      VecOp v;
      v.fn = NPU_V_MUL; v.rows = rows; v.cols = cols; v.batch = Hv;
      v.s0 = s0; v.rs0 = rs0; v.bs0 = bs0; v.s1 = s1; v.rs1 = rs1; v.cs1 = cs1; v.bs1 = bs1;
      v.d = d; v.rsD = rsD; v.bsD = bsD;
      g.vec(v);
    };
    auto gemm = [&](int64_t M, int64_t N, int64_t K, const void *A, int64_t lda, int64_t bsA, const void *B, int64_t ldb,
                    int64_t bsB, bool kn, void *Cp, int64_t ldc, int64_t bsC, float alpha, bool acc, int64_t batch,
                    std::vector<Ind> ind = {}, int dtB = NPU_DT_F32, int dtC = NPU_DT_F32) {
      GemmOp o;
      o.batch = batch; o.M = M; o.N = N; o.K = K;
      o.A = A; o.lda = lda; o.bsA = bsA; o.B = B; o.ldb = ldb; o.bsB = bsB; o.flags = kn ? NPU_GF_B_KN : 0;
      o.C = Cp; o.ldc = ldc; o.bsC = bsC; o.alpha = alpha; o.dtB = dtB; o.dtC = dtC;
      if (acc) { o.flags |= NPU_GF_ACCUM; o.beta = 1.f; }
      o.ind = std::move(ind);
      g.gemm(o);
    };
    // cumulative log-decay, exp(cum), decay mask
    {
      VecOp v;
      v.fn = NPU_V_CUMSUM; v.rows = Hv; v.cols = Cn;
      v.s0 = gam_ + r0 + t0; v.rs0 = TM * 4; v.d = cum_ + t0; v.rsD = TM * 4;
      g.vec(v);
      v.fn = NPU_V_EXP; v.s0 = cum_ + t0; v.d = ecum + t0; v.rsD = EH * 4;
      g.vec(v);
      VecOp m;
      m.fn = NPU_V_DECAY_MASK; m.rows = Cn; m.cols = Cn; m.batch = Hv;
      m.s0 = cum_ + t0; m.rs0 = 4; m.cs0 = 0; m.bs0 = TM * 4;
      m.s1 = cum_ + t0; m.rs1 = 0; m.cs1 = 1; m.bs1 = TM * 4;
      m.d = dm; m.rsD = DR * 4; m.bsD = DH * 4;
      g.vec(m);
    }
    // k*beta, v*beta, k*beta*exp(cum)
    vec_mul(kp, Hv * pk * 4, pk * 4, bet_ + r0 + t0, 4, 0, TM * 4, kb_, Dk * 4, TM * Dk * 4, Cn, Dk);
    vec_mul(conv_ + (r0 + t0) * C + 2 * Hk * Dk, C * 4, Dv * 4, bet_ + r0 + t0, 4, 0, TM * 4, vb_, Dv * 4, TM * Dv * 4, Cn,
            Dv);
    vec_mul(kb_, Dk * 4, TM * Dk * 4, ecum + t0, 4, 0, EH * 4, kbe_, Dk * 4, TM * Dk * 4, Cn, Dk);
    // M = I + strictly_lower((k beta) k^T * D), written block-diagonally into big_
    gemm(Cn, Cn, Dk, kb_, Dk * 4, TM * Dk * 4, kp, Hv * pk * 4, pk * 4, false, qk_, TM * 4, TM * TM * 4, 1.f, false, Hv);
    {
      VecOp v;
      v.fn = NPU_V_TRI_UNIT; v.rows = Cn; v.cols = Cn; v.batch = Hv;
      v.s0 = qk_; v.rs0 = TM * 4; v.bs0 = TM * TM * 4;
      v.s1 = dm; v.rs1 = DR * 4; v.bs1 = DH * 4;
      v.d = big_; v.rsD = NB * 4; v.bsD = Cn * (NB + 1) * 4;
      g.vec(v);
    }
    g.label("dn.chunk_inv", g.layer());
    for (int64_t sb = 1; sb < Cn; sb *= 2) {
      const int64_t P = NB / (2 * sb), bs = 2 * sb * (NB + 1) * 4;
      // X = C_blk A^-1 ;  lower-left = -D^-1 X
      gemm(sb, sb, sb, big_ + sb * NB, NB * 4, bs, big_, NB * 4, bs, true, xt_, sb * 4, sb * sb * 4, 1.f, false, P);
      gemm(sb, sb, sb, big_ + sb * NB + sb, NB * 4, bs, xt_, sb * 4, sb * sb * 4, true, big_ + sb * NB, NB * 4, bs, -1.f,
           false, P);
    }
    g.label("dn.chunk", g.layer());
    const int64_t bsM = Cn * (NB + 1) * 4;
    gemm(Cn, Dv, Cn, big_, NB * 4, bsM, vb_, Dv * 4, TM * Dv * 4, true, uu, Dv * 4, UH * 4, 1.f, false, Hv);
    gemm(Cn, Dk, Cn, big_, NB * 4, bsM, kbe_, Dk * 4, TM * Dk * 4, true, w_, Dk * 4, TM * Dk * 4, 1.f, false, Hv);
    // V' = U - W S;  o = s * ((q exp(cum)) S + ((q k^T) * D) V').  The state is read once: [W ; q exp(cum)] (the
    // second block in rows Cn.. of w_) times S into vb_ (free after U), then V' = U - X[:Cn] and o = s X[Cn:]
    // (bit-identical to the GEMM epilogues' -1 / s scaling)
    float *och = och_ + (r0 + t0) * Dv;
    if (2 * Cn <= TM) {
      vec_mul(qp, Hv * pk * 4, pk * 4, ecum + t0, 4, 0, EH * 4, w_ + Cn * Dk, Dk * 4, TM * Dk * 4, Cn, Dk);
      gemm(2 * Cn, Dv, Dk, w_, Dk * 4, TM * Dk * 4, S0, Dv * sb(), Dk * Dv * sb(), true, vb_, Dv * 4, TM * Dv * 4, 1.f,
           false, Hv, rd, sdt());
      VecOp v;
      v.fn = NPU_V_SUB; v.rows = Cn; v.cols = Dv; v.batch = Hv;
      v.s0 = uu; v.rs0 = Dv * 4; v.bs0 = UH * 4;
      v.s1 = vb_; v.rs1 = Dv * 4; v.bs1 = TM * Dv * 4;
      v.d = uu; v.rsD = Dv * 4; v.bsD = UH * 4;
      g.vec(v);
      VecOp o;
      o.fn = NPU_V_AXPBY; o.rows = Cn; o.cols = Dv; o.batch = Hv;
      o.s0 = vb_ + Cn * Dv; o.rs0 = Dv * 4; o.bs0 = TM * Dv * 4;
      o.d = och; o.rsD = Dv * 4; o.bsD = OR_ * Dv * 4;
      o.imm0 = qscale; o.imm1 = 0.f;
      g.vec(o);
    } else {
      gemm(Cn, Dv, Dk, w_, Dk * 4, TM * Dk * 4, S0, Dv * sb(), Dk * Dv * sb(), true, uu, Dv * 4, UH * 4, -1.f, true, Hv,
           rd, sdt());
      vec_mul(qp, Hv * pk * 4, pk * 4, ecum + t0, 4, 0, EH * 4, qe_, Dk * 4, TM * Dk * 4, Cn, Dk);
      gemm(Cn, Dv, Dk, qe_, Dk * 4, TM * Dk * 4, S0, Dv * sb(), Dk * Dv * sb(), true, och, Dv * 4, OR_ * Dv * 4, qscale,
           false, Hv, rd, sdt());
    }
    gemm(Cn, Cn, Dk, qp, Hv * pk * 4, pk * 4, kp, Hv * pk * 4, pk * 4, false, qk_, TM * 4, TM * TM * 4, qscale, false, Hv);
    vec_mul(qk_, TM * 4, TM * TM * 4, dm, DR * 4, 1, DH * 4, qk_, TM * 4, TM * TM * 4, Cn, Cn);
    gemm(Cn, Dv, Cn, qk_, TM * 4, TM * TM * 4, uu, Dv * 4, UH * 4, true, och, Dv * 4, OR_ * Dv * 4, 1.f, true, Hv);
    // S = exp(cum_last) S + (k * D[last, :])^T V'   (deferred verify: applied after acceptance, fixup_graph)
    if (!defer) {
      VecOp v;
      v.fn = NPU_V_MUL; v.rows = 1; v.cols = Dk * Dv; v.batch = Hv;
      v.s0 = S0; v.dt0 = sdt(); v.rs0 = 0; v.bs0 = Dk * Dv * sb();
      v.s1 = ecum + t0 + Cn - 1; v.rs1 = 0; v.cs1 = 0; v.bs1 = TM * 4;
      v.d = S0; v.dtD = sdt(); v.rsD = 0; v.bsD = Dk * Dv * sb();
      if (first) v.ind = {{6, st_reg}};
      g.vec(v);
    }
    if (!defer) {
      vec_mul(kp, Hv * pk * 4, pk * 4, dm + (Cn - 1) * TM, 4, 0, TM * TM * 4, kb_, Dk * 4, TM * Dk * 4, Cn, Dk);
      if (use_akm()) {  // S += (k * d)^T U: kb_ rows (tokens) as A stored K x M
        GemmOp o;
        o.batch = Hv; o.M = Dk; o.N = Dv; o.K = Cn;
        o.A = kb_; o.lda = Dk * 4; o.bsA = TM * Dk * 4; o.flags = NPU_GF_A_KM | NPU_GF_B_KN | NPU_GF_ACCUM;
        o.B = uu; o.ldb = Dv * 4; o.bsB = TM * Dv * 4;
        o.C = S0; o.dtC = sdt(); o.ldc = Dv * sb(); o.bsC = Dk * Dv * sb(); o.beta = 1.f;
        g.gemm(o);
      } else {
        gemm(Dk, Cn, Dk, ident_, Dk * 4, 0, kb_, Dk * 4, TM * Dk * 4, false, kdT_, TM * 4, Dk * TM * 4, 1.f, false, Hv);
        gemm(Dk, Dv, Cn, kdT_, TM * 4, Dk * TM * 4, uu, Dv * 4, TM * Dv * 4, true, S0, Dv * sb(), Dk * Dv * sb(), 1.f, true,
             Hv, {}, NPU_DT_F32, sdt());
      }
    }
    g.label("dn.recur", g.layer());
    t0 += Cn;
    first = false;
  }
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

// ================================================================ graphs ===
// mode bits: 1 inplace DeltaNet (prefill / plain decode), 2 logits of the last
// row per sequence, 4 logits of all rows, 8 keep final hidden (all rows, MTP)
Graph &Qwen35::step_graph(const std::vector<int> &seq_ids, int T, int mode) {
  const int B = (int)seq_ids.size();
  int key_b = 0;
  const bool banked = B > 7;  // more sequences than P-register banks: one shared bank, LOADR per sequence and layer
  if (banked) key_b = -(seq_ids[0] * 256 + B);
  else
    for (int s : seq_ids) key_b = key_b * 8 + s + 1;
  StepKey key{key_b, T, mode};
  auto it = graphs_.find(key);
  if (it != graphs_.end()) return *it->second;
  if ((int64_t)B * T > Mmax_ || T > Tmax_) throw std::runtime_error("step graph larger than the scratch buffers");
  const bool inplace = mode & 1;
  if (!inplace && T > n_slots_ && !deferred(T)) throw std::runtime_error("verify T exceeds DeltaNet state slots");
  char name[64];
  snprintf(name, sizeof name, "step_B%d_T%d_m%d", B, T, mode);
  auto g = std::make_unique<Graph>(name);
  const int64_t M = (int64_t)B * T, H = c.H;
  std::vector<Seq *> ss;
  std::vector<std::array<int, 6>> regs;
  std::vector<int> st;
  for (int b = 0; b < B; b++) {
    ss.push_back(&seqs_[(size_t)seq_ids[(size_t)b]]);
    const int rb = banked ? 0 : b;
    regs.push_back({preg::seq(rb, preg::LEN), preg::seq(rb, preg::COFS), preg::seq(rb, preg::KW),
                    preg::seq(rb, preg::KSW), preg::seq(rb, preg::VW), preg::seq(rb, preg::VSW)});
    st.push_back(preg::seq(rb, preg::ST));
  }
  emit_embed(*g, M, tok_, h_);
  g->label("rope");
  g->gather(M, c.rot * 4, rope_, posb_, cs_, c.rot * 4, c.rot * 4);
  const bool bat = mode & 16;
  if (bat && (T != 1 || !inplace || o_.gdn_vxu)) throw std::runtime_error("batched-static graphs need T=1 decode");
  if (banked && (!rtab_ || (!bat && !stab_))) throw std::runtime_error("more than 7 sequences: no register table");
  rtab_emit_ = banked;
  shp_emit_ = (mode & 256) ? o_.shared_prefix / 32 * 32 : 0;
  lazy_emit_ = (mode >> 6) & 3;
  if (lazy_emit_ && (inplace || !deferred(T))) throw std::runtime_error("--dn-lazy correction outside a deferred verify");
  for (int b = 1; bat && b < B; b++)
    if (seq_ids[(size_t)b] != seq_ids[0] + b) throw std::runtime_error("batched-static graphs need consecutive sequences");
  g->label("dn.conv_shift");
  if (bat)  // every sequence shifts by one row: static addresses, one descriptor
    g->copy2d((int64_t)B * c.n_dn, 3 * c.C * 4, ss[0]->win + c.C, ss[0]->win, win_layer_, win_layer_);
  else
    for (int b = 0; b < B; b++) {  // conv state = last 3 rows of the previous window (src offset in a P-register)
      const int cv = preg::seq(banked ? 0 : b, preg::CV);
      if (banked) g->loadr(cv, ctab_ + b);
      if (T > TD_)  // prefill chunk: into the shared window
        g->copy2d(c.n_dn, 3 * c.C * 4, nullptr, pwin_, win_layer_, pwin_layer_, {{6, cv}});
      else
        g->copy2d(c.n_dn, 3 * c.C * 4, nullptr, ss[(size_t)b]->win, win_layer_, win_layer_, {{6, cv}});
    }
  for (int64_t l = 0; l < c.L; l++) {
    const LayerW &w = lw_[(size_t)l];
    g->label("layer", (int)l);
    if (c.is_full[(size_t)l]) emit_attn(*g, w, c.sub[(size_t)l], h_, M, T, ss, regs, true, !inplace);
    else emit_dn(*g, w, c.sub[(size_t)l], M, T, ss, st, inplace, bat, (mode & 32) != 0);
    emit_mlp(*g, w, h_, M);
  }
  if (T > TD_) {  // the shared window's last 3 rows become the sequence's state rows (shift 0)
    g->label("dn.conv_shift");
    g->copy2d(c.n_dn, 3 * c.C * 4, pwin_ + (int64_t)T * c.C * 4, ss[0]->win, pwin_layer_, win_layer_);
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
  if (mode & 4) emit_head(*g, lm_head_, hf_, M, H * 4, amax_, logits_);
  else if (mode & 2) {
    if (mode & 8) emit_head(*g, lm_head_, hf_ + (T - 1) * H, B, T * H * 4, amax_, logits_);
    else emit_head(*g, lm_head_, hf_, B, H * 4, amax_, logits_);
  }
  rtab_emit_ = false;
  lazy_emit_ = 0;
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
void Qwen35::emit_mtp(Graph &g, int si, int64_t R, const float *hid_in, const int32_t *tok_in, const int32_t *pos_in,
                      const std::array<int, 6> &regs, bool causal, const int32_t *sel, int32_t *draft_out) {
  emit_mtp(g, {&seqs_[(size_t)si]}, R, hid_in, tok_in, pos_in, {regs}, causal, sel, draft_out);
}

// B = ss.size() sequences of T rows each (sequence b: rows bT..bT+T-1, its MTP KV cache, registers regs[b]); the row
// sel[b] of every sequence (all B rows of mhid_ if sel is null) goes through the draft head -> draft_out[b]
void Qwen35::emit_mtp(Graph &g, const std::vector<Seq *> &ss, int64_t T, const float *hid_in, const int32_t *tok_in,
                      const int32_t *pos_in, const std::vector<std::array<int, 6>> &regs, bool causal,
                      const int32_t *sel, int32_t *draft_out) {
  const int64_t H = c.H, B = (int64_t)ss.size(), R = B * T;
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
  g.label("mtp.layer", -2);
  emit_attn(g, mtpw_, -1, mh_, R, (int)T, ss, regs, causal);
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
  const float *hs = mhid_;
  if (sel) {
    g.label("mtp.select", -2);
    g.gather(B, H * 4, mhid_, sel, msel_h_, H * 4, H * 4);
    hs = msel_h_;
  }
  Lin dh = lm_head_;  // draft head: optionally only the first draft_vocab token ids (most frequent BPE merges)
  if (o_.draft_vocab > 0 && o_.draft_vocab < dh.N) dh.N = o_.draft_vocab;
  emit_head(g, dh, hs, B, H * 4, draft_out, logits_ + (logit_rows_ - B) * c.V);
}

// MTP batch over R rows (prefill chunk or the k+1 rows of the last verify),
// optionally followed by k-1 chained draft steps and the verify step of the
// k+1 tokens [vtok[0], drafts...] -- the whole speculative round in one graph.
Graph &Qwen35::mtp_graph(int R, bool chain_verify, int k, int si, int row0) {
  char name[80];
  snprintf(name, sizeof name, "mtp_R%d_%s_k%d", R, chain_verify ? "round" : "batch", k);
  if (si || row0) snprintf(name + strlen(name), sizeof name - strlen(name), "_s%d_r%d", si, row0);
  auto it = mgraphs_.find(name);
  if (it != mgraphs_.end()) return *it->second;
  auto g = std::make_unique<Graph>(name);
  // batch: hidden = hf_ rows of the previous main step, tokens = mtok (prefill: CPU)
  // or amax of the previous verify (round), positions mpos
  const int32_t *btok = chain_verify ? amax_ + row0 : mtok_;
  std::array<int, 6> breg{preg::M_LEN, preg::M_COFS, preg::M_KW, preg::M_KSW, preg::M_VW, preg::M_VSW};
  if (R > 0) emit_mtp(*g, si, R, hf_ + (int64_t)row0 * c.H, btok, mpos_, breg, true, msel_, vtok_ + 1);
  if (chain_verify) {
    std::array<int, 6> creg{preg::C_LEN, preg::C_LEN, preg::C_KW, preg::C_KSW, preg::C_VW, preg::C_VSW};
    for (int j = 1; j < k; j++) {
      // input: previous draft vtok[j] and its selected hidden; position mpos[R + j - 1]
      emit_mtp(*g, si, 1, msel_h_, vtok_ + j, mpos_ + R + j - 1, creg, false, msel_ + 1, vtok_ + 1 + j);
      g->label("mtp.chain_regs", -2);
      g->addr(preg::C_LEN, 1);
      g->addr(preg::C_KW, kv_row(c.D));
      g->addr(preg::C_VW, vstep(c.D));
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

Graph &Qwen35::mtp_batch_graph(int s0, int B, int T, int k) {
  char name[80];
  snprintf(name, sizeof name, "mtpb_s%d_B%d_T%d_k%d", s0, B, T, k);
  auto it = mgraphs_.find(name);
  if (it != mgraphs_.end()) return *it->second;
  if (!rtab_ || (int64_t)B * T > Mmax_ || k > o_.max_draft) throw std::runtime_error("mtp_batch_graph: too large");
  auto g = std::make_unique<Graph>(name);
  std::vector<Seq *> ss;
  for (int b = 0; b < B; b++) ss.push_back(&seqs_[(size_t)(s0 + b)]);
  const std::vector<std::array<int, 6>> regs(
      (size_t)B, {preg::seq(0, preg::LEN), preg::seq(0, preg::COFS), preg::seq(0, preg::KW), preg::seq(0, preg::KSW),
                  preg::seq(0, preg::VW), preg::seq(0, preg::VSW)});
  rtab_emit_ = true;
  rtab_mtp_ = 0;
  emit_mtp(*g, ss, T, hf_, amax_, mpos_, regs, true, mbsel_, mdr_);
  for (int j = 1; j < k; j++) {  // input: draft j of every sequence and its hidden (selected row, then chain rows)
    rtab_mtp_ = j;
    emit_mtp(*g, ss, 1, j == 1 ? msel_h_ : mhid_, mdr_ + (j - 1) * B, mcpos_ + (j - 1) * B, regs, false, nullptr,
             mdr_ + j * B);
  }
  rtab_emit_ = false;
  rtab_mtp_ = -1;
  g->finalize();
  Graph &ref = *g;
  mgraphs_[name] = std::move(g);
  return ref;
}

// ============================================================ execution ===
void Qwen35::set_seq_regs(int b, Seq &s, int T) {
  const int64_t D = c.D, pos = s.pos;
  psetr(preg::seq(b, preg::LEN), (uint64_t)(pos + T));
  psetr(preg::seq(b, preg::COFS), (uint64_t)npu_f2u((float)pos));
  psetr(preg::seq(b, preg::KW), (uint64_t)(uintptr_t)mp(s.k, pos * kv_row(D)));
  psetr(preg::seq(b, preg::VW), (uint64_t)(uintptr_t)mp(s.v, pos * vstep(D)));
  if (o_.kv8) {
    psetr(preg::seq(b, preg::KSW), (uint64_t)(uintptr_t)mp(s.ks, pos * D / 32 * 2));
    psetr(preg::seq(b, preg::VSW), (uint64_t)(uintptr_t)mp(s.vs, pos * 2));
  }
  psetr(preg::seq(b, preg::ST), (uint64_t)(uintptr_t)dn_addr(s.idx, s.slot, 0));
  psetr(preg::seq(b, preg::CV), (uint64_t)(uintptr_t)(s.win + s.shift * c.C));
}

void Qwen35::set_seq_table(int b, Seq &s, int T) {  // shared register bank (see rtab_)
  const int64_t D = c.D, pos = s.pos;
  for (int64_t a = 0; a < c.n_attn; a++) {
    uint64_t *e = rtab_at(b, a);
    e[0] = (uint64_t)(pos + T);
    e[1] = (uint64_t)npu_f2u((float)pos);
    e[2] = (uint64_t)(uintptr_t)mp(s.k, pos * kv_row(D) + a * k_layer_);
    e[4] = (uint64_t)(uintptr_t)mp(s.v, pos * vstep(D) + a * v_layer_);
    if (o_.kv8) {
      e[3] = (uint64_t)(uintptr_t)mp(s.ks, pos * D / 32 * 2 + a * ks_layer_);
      e[5] = (uint64_t)(uintptr_t)mp(s.vs, pos * 2 + a * vs_layer_);
    }
  }
  if (stab_) {
    for (int di = 0; di < c.n_dn; di++)
      stab_[(int64_t)b * std::max(1, c.n_dn) + di] = (uint64_t)(uintptr_t)dn_addr(s.idx, s.slot, di);
    ctab_[b] = (uint64_t)(uintptr_t)(s.win + s.shift * c.C);
  }
}

// MTP table entries of sequence b for mtp_batch_graph: the pass over the T verified rows at positions p..p+T-1,
// then chain step j (1..k-1) writing position s.pos - 1 + j (as set_mtp_batch_regs / set_mtp_chain_regs + ADDRs)
void Qwen35::set_mtp_table(int b, Seq &s, int p, int T, int k) {
  const int64_t D = c.D, na = std::max<int64_t>(1, c.n_attn);
  for (int j = 0; j < k; j++) {
    uint64_t *e = rtab_at(b, na + j);
    const int64_t q = j == 0 ? p : s.pos - 1 + j, len = j == 0 ? p + T : q + 1;
    // --mtp-window: attend to the last W positions (the pass's rows share the window start)
    const int64_t w0 = o_.mtp_window > 0 ? std::max<int64_t>(0, len - o_.mtp_window) : 0;
    e[0] = (uint64_t)(len - w0);
    e[1] = (uint64_t)npu_f2u((float)(q - w0));
    e[6] = (uint64_t)(uintptr_t)mp(s.mk, w0 * kv_row(D));
    e[8] = (uint64_t)(uintptr_t)mp(s.mv, w0 * vstep(D));
    if (o_.kv8) {
      e[7] = (uint64_t)(uintptr_t)mp(s.mks, w0 * D / 32 * 2);
      e[9] = (uint64_t)(uintptr_t)mp(s.mvs, w0 * 2);
    }
    e[2] = (uint64_t)(uintptr_t)mp(s.mk, q * kv_row(D));
    e[4] = (uint64_t)(uintptr_t)mp(s.mv, q * vstep(D));
    if (o_.kv8) {
      e[3] = (uint64_t)(uintptr_t)mp(s.mks, q * D / 32 * 2);
      e[5] = (uint64_t)(uintptr_t)mp(s.mvs, q * 2);
    }
  }
}

void Qwen35::set_mtp_batch_regs(Seq &s, int pos, int R) {
  const int64_t D = c.D;
  psetr(preg::M_LEN, (uint64_t)(pos + R));
  psetr(preg::M_COFS, (uint64_t)npu_f2u((float)pos));
  psetr(preg::M_KW, (uint64_t)(uintptr_t)mp(s.mk, pos * kv_row(D)));
  psetr(preg::M_VW, (uint64_t)(uintptr_t)mp(s.mv, pos * vstep(D)));
  if (o_.kv8) {
    psetr(preg::M_KSW, (uint64_t)(uintptr_t)mp(s.mks, pos * D / 32 * 2));
    psetr(preg::M_VSW, (uint64_t)(uintptr_t)mp(s.mvs, pos * 2));
  }
}

void Qwen35::set_mtp_chain_regs(Seq &s, int pos) {
  const int64_t D = c.D;
  psetr(preg::C_LEN, (uint64_t)(pos + 1));
  psetr(preg::C_KW, (uint64_t)(uintptr_t)mp(s.mk, pos * kv_row(D)));
  psetr(preg::C_VW, (uint64_t)(uintptr_t)mp(s.mv, pos * vstep(D)));
  if (o_.kv8) {
    psetr(preg::C_KSW, (uint64_t)(uintptr_t)mp(s.mks, pos * D / 32 * 2));
    psetr(preg::C_VSW, (uint64_t)(uintptr_t)mp(s.mvs, pos * 2));
  }
}

int Qwen35::prefill(int si, const std::vector<int32_t> &toks, std::vector<float> *logits, bool mtp) {
  Seq &s = seqs_[(size_t)si];
  const int n = (int)toks.size();
  if (s.pos + n > Lmax_) throw std::runtime_error("context overflow");
  lazy_prep({si}, 0, false);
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
    s.shift = T > TD_ ? 0 : T;  // a chunk of more than TD rows left the state rows at 0 (shared prefill window)
    s.slot = 0;
    if (mtp) {
      // MTP KV entries for anchors off..off+T-1: tokens x_{t+1}
      for (int t = 0; t < T; t++) {
        mtok_[t] = (off + t + 1 < n) ? toks[(size_t)(off + t + 1)] : next;
        mpos_[t] = s.pos - T + t;
      }
      msel_[0] = T - 1;
      Graph &mg = mtp_graph(T, false, 0, si);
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
  lazy_prep(sids, 1, false);
  bool bat = B > 1 && !o_.gdn_vxu;
  // a window last shifted by a multi-token step (prefill) is moved to where a one-token step leaves it (rows
  // shift..shift+2 -> 1..3; the NPU is idle, memory is shared), so the batched-static graph serves every step
  for (int b = 0; bat && b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    if (s.pos > 0 && s.shift != 1 && s.slot == 0) {
      for (int64_t l = 0; l < c.n_dn; l++) {
        char *w = reinterpret_cast<char *>(s.win) + l * win_layer_;
        memmove(w + c.C * 4, w + s.shift * c.C * 4, (size_t)(3 * c.C * 4));
      }
      s.shift = 1;
    }
  }
  for (int b = 0; b < B; b++) {
    const Seq &s = seqs_[(size_t)sids[(size_t)b]];
    if (s.slot != 0 || (s.shift != 1 && s.pos > 0) || sids[(size_t)b] != sids[0] + b) bat = false;
  }
  bool slot0 = !bat;
  for (int b = 0; b < B; b++) slot0 = slot0 && seqs_[(size_t)sids[(size_t)b]].slot == 0;
  Graph &g = step_graph(sids, 1, 1 | 2 | (bat ? 16 : 0) | (slot0 ? 32 : 0));
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    if (s.pos + 1 > Lmax_) throw std::runtime_error("context overflow");
    tok_[b] = toks[(size_t)b];
    posb_[b] = s.pos;
    if (B > 7) set_seq_table(b, s);
    else set_seq_regs(b, s, 1);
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
  const int pend = lazy_prep({si}, T, deferred(T) && c.n_dn > 0);
  Graph &g = step_graph({si}, T, 4 | (o_.mtp ? 8 : 0) | (pend << 6));
  for (int t = 0; t < T; t++) {
    tok_[t] = toks[(size_t)t];
    posb_[t] = s.pos + t;
  }
  set_seq_regs(0, s, T);
  run(g);
  if (logits) logits->assign(logits_, logits_ + (size_t)T * c.V);
  return std::vector<int32_t>(amax_, amax_ + T);
}


// --shared-prefix: a batched verify step attends to its first S positions (the option rounded down to 32) once for all
// sequences when every sequence holds the same S tokens there (their K / V rows are then bit-identical) and is past them
int Qwen35::shared_prefix_ok(const std::vector<int> &sids, int T) const {
  const int S = o_.shared_prefix / 32 * 32;
  const int64_t G = c.Hq / c.Hkv;
  if (S <= 0 || sids.size() < 2 || T < 2 || T > 8 || G * T > 64 || !aog_) return 0;
  const Seq &a = seqs_[(size_t)sids[0]];
  for (int si : sids) {
    const Seq &s = seqs_[(size_t)si];
    if (s.pos < S || (int)s.hist.size() < S || (int)a.hist.size() < S) return 0;
    if (!std::equal(s.hist.begin(), s.hist.begin() + S, a.hist.begin())) return 0;
  }
  // NL_SHP_CHECK=1 (host emulation): the cached prefix rows must be byte-identical to sequence 0's
  static const bool chk = getenv("NL_SHP_CHECK") && atoi(getenv("NL_SHP_CHECK"));
  if (chk) {
    const int64_t D = c.D, L = Lmax_;
    for (int si : sids) {
      const Seq &s = seqs_[(size_t)si];
      int64_t bad = 0;
      for (int64_t l = 0; l < c.n_attn; l++)
        for (int64_t h = 0; h < c.Hkv; h++) {
          const int64_t ko = l * k_layer_ + h * L * kv_row(D), so = l * ks_layer_ + h * L * D / 32 * 2;
          const int64_t vso = l * vs_layer_ + h * L * 2;
          bad += memcmp((char *)s.k + ko, (char *)a.k + ko, (size_t)(S * kv_row(D))) != 0;
          bad += memcmp((char *)s.v + ko, (char *)a.v + ko, (size_t)(S * kv_row(D))) != 0;
          bad += memcmp((char *)s.ks + so, (char *)a.ks + so, (size_t)(S * D / 32 * 2)) != 0;
          bad += memcmp((char *)s.vs + vso, (char *)a.vs + vso, (size_t)(S * 2)) != 0;
        }
      if (bad) fprintf(stderr, "shared prefix: sequence %d differs from %d in %lld (layer, head, plane) blocks\n", si,
                       sids[0], (long long)bad);
    }
  }
  return S;
}

std::vector<int32_t> Qwen35::verify_seqs(const std::vector<int> &sids, const std::vector<int32_t> &toks, int T) {
  const int B = (int)sids.size();
  const int pend = lazy_prep(sids, T, deferred(T) && c.n_dn > 0);
  const bool shp = shared_prefix_ok(sids, T) > 0;
  static bool told = false;
  if (shp && !told && !o_.quiet_shp) {
    fprintf(stderr, "shared prefix: %d positions read once for the batch\n", o_.shared_prefix / 32 * 32);
    told = true;
  }
  Graph &g = step_graph(sids, T, 4 | (o_.mtp ? 8 : 0) | (pend << 6) | (shp ? 256 : 0));
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    if (s.pos + T > Lmax_) throw std::runtime_error("context overflow");
    for (int t = 0; t < T; t++) {
      tok_[b * T + t] = toks[(size_t)(b * T + t)];
      posb_[b * T + t] = s.pos + t;
    }
    if (B > 7) set_seq_table(b, s, T);
    else set_seq_regs(b, s, T);
  }
  run(g);
  return std::vector<int32_t>(amax_, amax_ + (int64_t)B * T);
}

// Post-acceptance DeltaNet update of a deferred verify step of sequences s0..s0+B-1, sequence b with n accepted
// tokens (+1): S <- exp(cum[n-1]) S + (k * D[n-1, :])^T V' in every layer, batched over the B x Hv (sequence, head)
// pairs.  exp(cum[n-1]) and the mask row n-1 are gathered by fxidx_ (written per step); the update runs over the
// T rows of the step: the mask row is 0 past n-1 (exactly the rank-n update).
Graph &Qwen35::fixup_graph(int s0, int B, int T) {
  // --dn-lazy with R: p updates pending.  p + 1 < R: "store" (keep this step's update with them: their k d rows decay
  // with this step, E *= e, no state pass); p + 1 == R: "fold" all R into the state at once (K = R T)
  const int p = o_.dn_lazy ? seqs_[(size_t)s0].npend : 0;
  const int phase = o_.dn_lazy ? (p + 1 < lazyR_ ? 1 : 2) : 0;
  char name[64];
  snprintf(name, sizeof name, "gdn_fixup_s%d_B%d_T%d_p%d_%d", s0, B, T, phase, p);
  auto it = mgraphs_.find(name);
  if (it != mgraphs_.end()) return *it->second;
  auto g = std::make_unique<Graph>(name);
  const int64_t Hv = c.Hv, Dk = c.Dk, Dv = c.Dv, pk = pack_stride(), ns = o_.max_seqs, TD = TD_, NBH = (int64_t)B * Hv;
  const int64_t R = lazyR_, CCS = std::max<int64_t>(1, R - 1) * TD, PR = (int64_t)p * T;
  auto scale = [&](float *x, int64_t rows, int64_t cols, int64_t bs, float *d, int64_t bsd) {  // x * e per pair
    VecOp v;
    v.fn = NPU_V_MUL; v.rows = rows; v.cols = cols; v.batch = NBH;
    v.s0 = x; v.rs0 = cols * 4; v.bs0 = bs * 4;
    v.s1 = fxe_; v.rs1 = 0; v.cs1 = 0; v.bs1 = 4;
    v.d = d; v.rsD = cols * 4; v.bsD = bsd * 4;
    g->vec(v);
  };
  for (int di = 0; di < c.n_dn; di++) {
    const int64_t blk = ((int64_t)di * ns + s0) * Hv;  // this layer's blocks of sequences s0..
    float *pkd = pkdL_ ? pkdL_ + blk * CCS * Dk : nullptr;
    g->label("dn.fixup", -3);
    // the first stored update's decay becomes E directly; later ones multiply it (and the stored rows)
    float *ecum_dst = phase == 1 && p == 0 ? peL_ + blk : fxe_;
    g->gather(NBH, 4, ecL_ + (int64_t)di * ns * Hv * TD, fxidx_, ecum_dst, 4, 4);
    g->gather(NBH, TD * 4, dmL_ + (int64_t)di * ns * Hv * TD * TD, fxidx_, fxd_, TD * 4, TD * 4);
    if (phase == 1 && p > 0) {
      scale(pkd, PR, Dk, CCS * Dk, pkd, CCS * Dk);  // the stored rows decay with this step
      scale(peL_ + blk, 1, 1, 1, peL_ + blk, 1);    // E *= e
    }
    // k rows x mask row n-1: kbB_ (plain), after the stored rows (store) or the fold's rows [p T, (p + 1) T) (fold)
    float *kd = phase == 1 ? pkd + PR * Dk : phase == 2 ? foldA_ + PR * Dk : kbB_;
    const int64_t kdbs = phase == 1 ? CCS * Dk : phase == 2 ? R * TD * Dk : TD * Dk;
    VecOp k;  // k rows x mask row n-1
    k.fn = NPU_V_MUL; k.rows = T; k.cols = Dk; k.batch = NBH;
    k.s0 = packL_ + blk * TD * pk; k.rs0 = pk * 4; k.bs0 = TD * pk * 4;
    k.s1 = fxd_; k.rs1 = 4; k.cs1 = 0; k.bs1 = TD * 4;
    k.d = kd; k.rsD = Dk * 4; k.bsD = kdbs * 4;
    g->vec(k);
    if (phase == 1) continue;
    const float *beta = fxe_;
    int64_t K = T;
    const float *A = kbB_;
    int64_t bsA = TD * Dk;
    if (phase == 2) {
      scale(pkd, PR, Dk, CCS * Dk, foldA_, R * TD * Dk);  // the pending rows decay with this step
      VecOp e;  // beta = E e
      e.fn = NPU_V_MUL; e.rows = NBH; e.cols = 1; e.batch = 1;
      e.s0 = peL_ + blk; e.rs0 = 4; e.s1 = fxe_; e.rs1 = 4; e.cs1 = 0;
      e.d = fxe2_; e.rsD = 4;
      g->vec(e);
      beta = fxe2_; K = PR + T; A = foldA_; bsA = R * TD * Dk;
    }
    GemmOp up;  // S = beta S + kd^T V' (beta per (sequence, head) as the epilogue's beta; fold: K = R T rows)
    up.batch = NBH; up.M = Dk; up.N = Dv; up.K = K;  // rows past T: mask 0
    if (use_akm()) {  // kd rows (tokens) as A stored K x M
      up.A = A; up.lda = Dk * 4; up.bsA = bsA * 4; up.flags = NPU_GF_A_KM;
    } else {
      GemmOp tr;
      tr.batch = NBH; tr.M = Dk; tr.N = K; tr.K = Dk;
      tr.A = ident_; tr.lda = Dk * 4; tr.bsA = 0;
      tr.B = A; tr.ldb = Dk * 4; tr.bsB = bsA * 4;
      tr.C = kdB_; tr.ldc = PQ_ * 4; tr.bsC = Dk * PQ_ * 4;
      g->gemm(tr);
      up.A = kdB_; up.lda = PQ_ * 4; up.bsA = Dk * PQ_ * 4;
    }
    up.B = uL_ + blk * uPS_; up.ldb = Dv * 4; up.bsB = uPS_ * 4; up.flags |= NPU_GF_B_KN | NPU_GF_ACCUM;
    up.C = dn_addr(s0, 0, di); up.dtC = sdt(); up.ldc = Dv * sb(); up.bsC = Dk * Dv * sb(); up.beta = 1.f;
    up.flags |= NPU_GF_BETA_VEC; up.svec = beta; up.sstride = 4;
    g->gemm(up);
  }
  g->finalize();
  Graph &ref = *g;
  mgraphs_[name] = std::move(g);
  return ref;
}

// --dn-lazy: S = E S + (k d)^T V' with sequence si's p pending updates (before any step that reads the state directly)
Graph &Qwen35::lazy_flush_graph(int si, int T, int p) {
  char name[64];
  snprintf(name, sizeof name, "gdn_flush_s%d_T%d_%d", si, T, p);
  auto it = mgraphs_.find(name);
  if (it != mgraphs_.end()) return *it->second;
  auto g = std::make_unique<Graph>(name);
  const int64_t Hv = c.Hv, Dk = c.Dk, Dv = c.Dv, ns = o_.max_seqs, TD = TD_;
  const int64_t CCS = std::max<int64_t>(1, lazyR_ - 1) * TD, K = (int64_t)p * T;
  for (int di = 0; di < c.n_dn; di++) {
    const int64_t blk = ((int64_t)di * ns + si) * Hv;
    g->label("dn.flush", -3);
    GemmOp up;
    up.batch = Hv; up.M = Dk; up.N = Dv; up.K = K;
    if (use_akm()) {
      up.A = pkdL_ + blk * CCS * Dk; up.lda = Dk * 4; up.bsA = CCS * Dk * 4; up.flags = NPU_GF_A_KM;
    } else {
      GemmOp tr;
      tr.batch = Hv; tr.M = Dk; tr.N = K; tr.K = Dk;
      tr.A = ident_; tr.lda = Dk * 4; tr.bsA = 0;
      tr.B = pkdL_ + blk * CCS * Dk; tr.ldb = Dk * 4; tr.bsB = CCS * Dk * 4;
      tr.C = kdB_; tr.ldc = PQ_ * 4; tr.bsC = Dk * PQ_ * 4;
      g->gemm(tr);
      up.A = kdB_; up.lda = PQ_ * 4; up.bsA = Dk * PQ_ * 4;
    }
    up.B = uL_ + blk * uPS_; up.ldb = Dv * 4; up.bsB = uPS_ * 4; up.flags |= NPU_GF_B_KN | NPU_GF_ACCUM;
    up.C = dn_addr(si, 0, di); up.dtC = sdt(); up.ldc = Dv * sb(); up.bsC = Dk * Dv * sb(); up.beta = 1.f;
    up.flags |= NPU_GF_BETA_VEC; up.svec = peL_ + blk; up.sstride = 4;
    g->gemm(up);
  }
  g->finalize();
  Graph &ref = *g;
  mgraphs_[name] = std::move(g);
  return ref;
}

// --dn-lazy: before a step of sequences sids with T rows: flush the pending updates it cannot carry (a step that
// reads the state directly, pending updates of another T, a batch whose sequences hold different numbers of them);
// returns how many every sequence has (the verify then corrects with them)
int Qwen35::lazy_prep(const std::vector<int> &sids, int T, bool deferred_step) {
  if (!o_.dn_lazy || sids.empty()) return 0;
  const int p0 = seqs_[(size_t)sids[0]].npend;
  bool keep = deferred_step && p0 > 0;
  for (int si : sids) keep = keep && seqs_[(size_t)si].npend == p0 && seqs_[(size_t)si].pend == T;
  for (int si : sids) {
    Seq &s = seqs_[(size_t)si];
    if (s.npend && !keep) {
      run(lazy_flush_graph(si, s.pend, s.npend));
      s.pend = s.npend = 0;
    }
  }
  return keep ? p0 : 0;
}

void Qwen35::commit_seqs(const std::vector<int> &sids, const std::vector<int> &ns, int T) {
  const int B = (int)sids.size();
  const bool d = deferred(T) && c.n_dn > 0;
  for (int b = 0; d && b < B; b++) {
    const Seq &s = seqs_[(size_t)sids[(size_t)b]];
    const int n = ns[(size_t)b];
    if (s.slot != 0 || sids[(size_t)b] != sids[0] + b || n < 1 || n > T)
      throw std::runtime_error("deferred commit: consecutive sequences, state in slot 0, 1 <= n <= T");
    for (int64_t h = 0; h < c.Hv; h++) fxidx_[b * c.Hv + h] = (int32_t)(((int64_t)s.idx * c.Hv + h) * TD_ + n - 1);
  }
  if (d) {
    for (int b = 1; o_.dn_lazy && b < B; b++)
      if (seqs_[(size_t)sids[(size_t)b]].npend != seqs_[(size_t)sids[0]].npend)
        throw std::runtime_error("--dn-lazy commit: mixed pending updates");
    run(fixup_graph(sids[0], B, T));
  }
  for (int b = 0; b < B; b++) {
    Seq &s = seqs_[(size_t)sids[(size_t)b]];
    const int n = ns[(size_t)b];
    if (d && o_.dn_lazy) {  // store -> one more pending; fold -> none
      s.npend = s.npend + 1 < lazyR_ ? s.npend + 1 : 0;
      s.pend = s.npend ? T : 0;
    }
    s.slot = d ? 0 : n - 1;
    s.pos += n;
    s.shift = n;
  }
}

void Qwen35::commit(int si, int n, int T) { commit_seqs({si}, {n}, T); }

}  // namespace nl
