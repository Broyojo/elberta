// Common engine infrastructure: weight access, activation buffers, linear
// layers (FP / block-scaled integer GEMM), LM head, execution and tracing.
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "engine.h"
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

WFmt parse_fmt(const std::string &s) {
  if (s == "f32") return WF_F32;
  if (s == "bf16") return WF_BF16;
  if (s == "q8") return WF_Q8;
  if (s == "q4") return WF_Q4;
  throw std::runtime_error("bad weight dtype " + s);
}

int npu_dt(WFmt f) {
  switch (f) {
  case WF_F32: return NPU_DT_F32;
  case WF_BF16: return NPU_DT_BF16;
  case WF_Q8: return NPU_DT_I8;
  case WF_Q4: return NPU_DT_I4;
  }
  return NPU_DT_F32;
}

Lin Engine::lin(const std::string &name) const {
  const NlTensor &t = m_.get(name);
  Lin l;
  l.w = t.data;
  l.s = t.scales;
  l.N = t.rows();
  l.K = t.cols();
  l.fmt = parse_fmt(t.dtype);
  return l;
}

const float *Engine::f32(const std::string &name) const {
  const NlTensor &t = m_.get(name);
  if (t.dtype != "f32") throw std::runtime_error(name + ": expected f32");
  return reinterpret_cast<const float *>(t.data);
}

Engine::Engine(const NlModel &m, const EngineOpts &o) : m_(m), o_(o) {}
Engine::~Engine() = default;

bool Engine::is_eos(int32_t t) const {
  for (int x : eos)
    if (x == t) return true;
  return false;
}

void Engine::alloc_common(int64_t M, int64_t Kmax, int64_t logit_rows) {
  Mmax_ = M;
  Kmax_ = Kmax;
  xq_ = arena_.alloc_t<int8_t>((size_t)(M * Kmax));
  xs_ = arena_.alloc_t<uint16_t>((size_t)(M * Kmax / 32 + 64));
  xf_ = arena_.alloc_t<float>((size_t)(M * Kmax));
  logit_rows_ = logit_rows;
  logits_ = arena_.alloc_t<float>((size_t)(logit_rows * vocab));
  tok_ = arena_.alloc_t<int32_t>((size_t)M);
  posb_ = arena_.alloc_t<int32_t>((size_t)M);
  amax_ = arena_.alloc_t<int32_t>((size_t)M);
}

void Engine::linear(Graph &g, const Lin &W, int64_t M, const Act &a, float *out, int64_t ldc, bool accum, float alpha) {
  GemmOp op;
  op.M = M; op.N = W.N; op.K = W.K;
  op.B = W.w; op.dtB = npu_dt(W.fmt);
  op.C = out; op.dtC = NPU_DT_F32; op.ldc = M > 1 ? ldc : 0;
  op.alpha = alpha;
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

Act Engine::quant_act(Graph &g, const float *src, int64_t ld_src, int64_t M, int64_t K) {
  VecOp v;
  v.fn = NPU_V_QUANT_Q8; v.rows = M; v.cols = K;
  v.s0 = src; v.rs0 = ld_src;
  v.d = xq_; v.dtD = NPU_DT_I8; v.rsD = K;
  v.s2 = xs_; v.dt2 = NPU_DT_F16; v.rs2 = K / 32 * 2;
  g.vec(v);
  Act a;
  a.q = xq_; a.s = xs_; a.ldq = K; a.lds = K / 32 * 2;
  return a;
}

// LM head (+ optional softcap) + greedy argmax over `nrows` rows of already
// normalised f32 hidden states hsrc (row stride ld_rows bytes).
void Engine::emit_head(Graph &g, const Lin &head, const float *hsrc, int64_t nrows, int64_t ld_rows, int32_t *amax_out,
                       float *logits_out, float softcap) {
  const int64_t H = head.K, V = head.N;
  g.label("lm_head", -1);
  Act a;
  if (head.is_int()) a = quant_act(g, hsrc, ld_rows, nrows, H);
  else { a.f = hsrc; a.ldf = ld_rows; }
  linear(g, head, nrows, a, logits_out, V * 4, false);
  if (softcap > 0) {
    g.label("softcap", -1);
    VecOp v;
    v.fn = NPU_V_SOFTCAP; v.rows = nrows; v.cols = V;
    v.s0 = logits_out; v.rs0 = V * 4; v.d = logits_out; v.rsD = V * 4;
    v.imm0 = softcap;
    g.vec(v);
  }
  g.label("argmax", -1);
  VecOp v;
  v.fn = NPU_V_RARGMAX; v.rows = nrows; v.cols = V;
  v.s0 = logits_out; v.rs0 = V * 4;
  v.d = amax_out; v.dtD = NPU_DT_I32; v.rsD = 4;
  g.vec(v);
}

std::unique_ptr<Engine> make_gemma4(const NlModel &m, const EngineOpts &o);

std::unique_ptr<Engine> make_engine(const NlModel &m, const EngineOpts &o) {
  std::string a = m.config().gets("arch", "");
  if (a == "qwen3_5") return std::make_unique<Qwen35>(m, o);
  if (a == "gemma4") return make_gemma4(m, o);
  throw std::runtime_error("unsupported architecture '" + a + "'");
}

void Engine::run(Graph &g) {
  last_graph_size = g.size();
  exec_count++;
  desc_count += g.size();
  if (tracing && trace_supported() && traces.size() < trace_limit) {
    traces.emplace_back();
    Json meta = trace_meta;
    meta.set("seq0_pos_before", Json(seqs_.empty() ? 0 : seqs_[0].pos));
    meta.set("descriptors_in_graph", Json((uint64_t)g.size()));
    traces.back().meta = meta;
    run_traced(g, traces.back());
    traces.back().tag = trace_tag;
  } else {
    g.run();
  }
}

}  // namespace nl
