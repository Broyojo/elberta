// npu-llm inference engine: model state, captured step graphs, execution.
#pragma once
#include <cstdint>
#include <map>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "fileio.h"
#include "graph.h"
#include "npu_ucode_lib.h"

namespace nl {

enum WFmt { WF_F32 = 0, WF_BF16, WF_Q8, WF_Q4 };
const char *wfmt_name(WFmt f);
WFmt parse_fmt(const std::string &s);
int npu_dt(WFmt f);

// a linear layer weight [N, K] as stored in the model file
struct Lin {
  const void *w = nullptr;
  const uint16_t *s = nullptr;  // fp16 block-32 scales (Q4/Q8)
  int64_t N = 0, K = 0;
  WFmt fmt = WF_F32;
  bool is_int() const { return fmt == WF_Q4 || fmt == WF_Q8; }
  uint64_t bytes() const;
};

// activation operand of a linear layer: f32 rows and/or int8 rows + scales
struct Act {
  const float *f = nullptr;
  int64_t ldf = 0;  // bytes
  const int8_t *q = nullptr;
  const uint16_t *s = nullptr;
  int64_t ldq = 0, lds = 0;  // bytes
};

struct EngineOpts {
  int max_ctx = 4096;
  int max_seqs = 1;       // sequences with independent state (batched decoding)
  int prefill_chunk = 64; // tokens per prefill graph
  int max_draft = 0;      // speculative drafts per step (verify T = max_draft + 1)
  bool kv8 = true;        // quantised KV cache, int8 (else bf16, or f32 if kv_f32)
  bool kv4 = false;       // with kv8: int4 instead of int8 (K block-32 scales, V one scale per token, qmax 7)
  bool kv_rot = false;    // Hadamard-rotate q, k, v per head before the KV quantisers (attention output rotated back)
  bool kv_f32 = false;    // f32 KV cache (validation)
  bool mtp = false;       // allocate / run the MTP head
  bool gdn_vxu = false;       // Gated-DeltaNet recurrence as one fused VXU program (else FP32 GEMMs on the MXU)
  bool gdn_deferred = true;  // verify steps: chunked WY form, DeltaNet state update deferred until after acceptance
  bool v_nk = false;         // V cache transposed, [D][Lmax] per KV head (int8 KV): P.V reads it N x K
  bool attn_s16 = false;     // attention scores (QK output, read by the fused softmax + P' quantiser) stored in fp16
  bool gdn_f16 = false;      // Gated-DeltaNet state stored in fp16 between steps (GEMM operand / accumulate in fp32)
  int64_t draft_vocab = 0;   // MTP draft head over token ids [0, draft_vocab) only (0 = full vocabulary)
  int mtp_window = 0;        // batched MTP drafting attends to the last W positions of each MTP KV cache (0 = all)
  bool quiet_shp = false;
  int shared_prefix = 0;     // batched verify: the first N tokens (rounded down to 32) are the same in every sequence (an
                             // agent application's system prompt and tools): their K / V are read once for the batch
  bool dn_lazy = false;      // deferred verify: the DeltaNet state updates of R - 1 steps kept pending and folded with
                             // the R-th step's (K = R T); a step with updates pending corrects its state product
  int dn_lazy_r = 2;         // R
};

// Per-sequence recurrent state bookkeeping
struct Seq {
  int idx = 0;    // index in the engine's sequence table
  int pos = 0;    // tokens in the cache (next position)
  int shift = 0;  // conv-window rows owed by the last step
  int slot = 0;   // DeltaNet state slot holding the current state
  int mtp_pos = 0;
  int pend = 0;   // --dn-lazy: rows T of the pending rank-T DeltaNet updates (0 = none)
  int npend = 0;  // --dn-lazy: their number (< R)
  std::vector<int32_t> hist;  // all tokens (prompt + generated)
  // memory
  void *k = nullptr, *ks = nullptr, *v = nullptr, *vs = nullptr;  // attention caches (all attn layers)
  float *dn = nullptr;   // DeltaNet state slots [slot][layer][Hv][Dv][Dk+1]
  float *win = nullptr;  // conv windows [layer][3+Tmax][C]
  void *mk = nullptr, *mks = nullptr, *mv = nullptr, *mvs = nullptr;  // MTP KV cache
};

// P-register map
// P7 is reserved for the tensor-parallel barrier epoch (tiles.h)
namespace preg {
constexpr int M_LEN = 0, M_COFS = 1, M_KW = 2, M_KSW = 3, M_VW = 4, M_VSW = 5;  // MTP batch
constexpr int C_LEN = 56, C_KW = 57, C_KSW = 58, C_VW = 59, C_VSW = 60;         // MTP chain (B=1 only)
constexpr int SEQ0 = 8, PER_SEQ = 8;
constexpr int LEN = 0, COFS = 1, KW = 2, KSW = 3, VW = 4, VSW = 5, ST = 6, CV = 7;
inline int seq(int b, int k) { return SEQ0 + PER_SEQ * b + k; }
}  // namespace preg

struct StepKey {
  int B, T, mode;  // mode bits: 1 inplace, 2 logits-last, 4 logits-all, 8 keep hidden
  bool operator<(const StepKey &o) const {
    return B != o.B ? B < o.B : T != o.T ? T < o.T : mode < o.mode;
  }
};

// Common engine infrastructure (weights access, activation buffers, LM head,
// execution / tracing) and the interface used by the generation drivers.
class Engine {
 public:
  Engine(const NlModel &m, const EngineOpts &o);
  virtual ~Engine();
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;

  std::string arch;
  int64_t vocab = 0, hidden = 0;
  std::vector<int> eos;
  WFmt wfmt = WF_F32;

  // Run toks for sequence s (chunked prefill); returns the greedy next token;
  // logits of every position -> *logits ([n, V]) if given.
  virtual int prefill(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr,
                      bool mtp = false) = 0;
  // one decode step (T = 1) for sequences seqs[b] with input tokens toks[b]
  virtual std::vector<int32_t> decode(const std::vector<int> &seqs, const std::vector<int32_t> &toks,
                                      std::vector<float> *logits = nullptr) = 0;
  // verify step: T = toks.size() tokens (recurrent states kept per token);
  // returns argmax of every position; call commit(s, n_accepted, T) afterwards
  virtual std::vector<int32_t> verify(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr) = 0;
  virtual void commit(int s, int n_accepted, int T) = 0;
  virtual void reset(int s) = 0;
  virtual Graph &step_graph(const std::vector<int> &seqs, int T, int mode) = 0;
  virtual uint64_t weight_bytes() const = 0;
  virtual std::string describe() const = 0;
  virtual int verify_mode() const { return 4; }

  bool is_eos(int32_t t) const;
  Seq &seq(int i) { return seqs_[(size_t)i]; }
  int max_seqs() const { return (int)seqs_.size(); }
  const EngineOpts &opts() const { return o_; }
  size_t arena_bytes() const { return arena_.used(); }
  float *logits_buf() { return logits_; }
  int32_t *amax_buf() { return amax_; }

  // tracing
  bool tracing = false;
  std::string trace_tag;
  Json trace_meta = Json::object();
  std::vector<RunTrace> traces;
  void run(Graph &g);
  size_t last_graph_size = 0;
  uint64_t exec_count = 0, desc_count = 0;  // npu.exec calls / descriptors issued so far
  size_t trace_limit = 1000;  // at most this many traced graph runs

 protected:
  const NlModel &m_;
  EngineOpts o_;
  Arena arena_;
  std::vector<Seq> seqs_;
  std::map<StepKey, std::unique_ptr<Graph>> graphs_;

  Lin lin(const std::string &name) const;
  const float *f32(const std::string &name) const;
  int64_t kv_bytes() const { return o_.kv8 ? 1 : o_.kv_f32 ? 4 : 2; }
  int kv_dt() const { return o_.kv_f32 ? NPU_DT_F32 : NPU_DT_BF16; }
  // bytes of one cached token row of one head (int4: two per byte), and the quantised cache's dtype / programs
  int64_t vstep(int64_t D) const { return o_.v_nk ? 1 : kv_row(D); }  // V cache bytes per token position
  int64_t kv_row(int64_t D) const { return o_.kv8 && o_.kv4 ? D / 2 : D * kv_bytes(); }
  int kv_qdt() const { return o_.kv4 ? NPU_DT_I4 : NPU_DT_I8; }
  uint32_t kv_kquant() const { return o_.kv4 ? NPU_V_QUANT_Q4 : NPU_V_QUANT_Q8; }
  uint32_t kv_vquant() const { return o_.kv4 ? NPU_V_QUANT_Q4_ROW : NPU_V_QUANT_Q8_ROW; }

  // activation buffers (rows = Mmax_, cols <= Kmax_) and step I/O
  int64_t Mmax_ = 0, Kmax_ = 0, logit_rows_ = 0;
  int8_t *xq_ = nullptr;
  uint16_t *xs_ = nullptr;
  float *xf_ = nullptr, *logits_ = nullptr;
  int32_t *tok_ = nullptr, *posb_ = nullptr, *amax_ = nullptr;
  void alloc_common(int64_t M, int64_t Kmax, int64_t logit_rows);

  void linear(Graph &g, const Lin &W, int64_t M, const Act &a, float *out, int64_t ldc, bool accum,
              float alpha = 1.f);
  // f32 rows -> int8 + block scales in xq_/xs_ (QUANT_Q8)
  Act quant_act(Graph &g, const float *src, int64_t ld_src, int64_t M, int64_t K);
  // LM head (+ optional final-logit softcap) + greedy argmax over nrows normalised rows
  void emit_head(Graph &g, const Lin &head, const float *hsrc, int64_t nrows, int64_t ld_rows, int32_t *amax_out,
                 float *logits_out, float softcap = 0.f);
};

class Qwen35 : public Engine {
 public:
  Qwen35(const NlModel &m, const EngineOpts &o);
  ~Qwen35() override;

  // ---- model description
  struct Cfg {
    int64_t H, L, V, I, Hq, Hkv, D, rot, Hk, Hv, Dk, Dv, C;  // C = conv channels
    double theta, eps;
    bool tie, has_mtp;
    std::vector<bool> is_full;
    int n_attn = 0, n_dn = 0;
    std::vector<int> sub;  // index among its kind
  } c;

  int prefill(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr, bool mtp = false) override;
  std::vector<int32_t> decode(const std::vector<int> &seqs, const std::vector<int32_t> &toks,
                              std::vector<float> *logits = nullptr) override;
  std::vector<int32_t> verify(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr) override;
  void commit(int s, int n_accepted, int T) override;
  // commit the verify step of sequences sids (consecutive) with ns[b] accepted tokens + 1 each: one fix-up graph
  void commit_seqs(const std::vector<int> &sids, const std::vector<int> &ns, int T);
  void reset(int s) override;
  Graph &step_graph(const std::vector<int> &seqs, int T, int mode) override;
  uint64_t weight_bytes() const override;
  std::string describe() const override;
  int verify_mode() const override { return 4 | (o_.mtp ? 8 : 0); }

  // MTP speculative decoding (generate.cc)
  // si: the sequence whose MTP cache the graph uses; row0: first row of its hidden / argmax rows in hf_ / amax_
  Graph &mtp_graph(int R, bool chain_verify, int k, int si = 0, int row0 = 0);
  // one verify step of T rows for each of the sequences sids (toks: B x T, row-major); argmax of every row
  std::vector<int32_t> verify_seqs(const std::vector<int> &sids, const std::vector<int32_t> &toks, int T);
  void set_seq_regs(int b, Seq &s, int T);
  void set_seq_table(int b, Seq &s, int T = 1);
  // batched MTP drafting for sequences s0..s0+B-1 after a verify step of T = k + 1 rows each, all in one graph: the
  // MTP pass over the B x T verified rows (hidden hf_, tokens amax_, positions mpos_), the row mbsel_[b] of every
  // sequence selected, then k - 1 chained passes of B rows (positions mcpos_[(j - 1) B + b]); draft j of sequence b
  // in mdr_[j B + b].  Every sequence's MTP attention LOADRs its registers from the table (set_mtp_table).
  Graph &mtp_batch_graph(int s0, int B, int T, int k);
  void set_mtp_table(int b, Seq &s, int p, int T, int k);
  int32_t *mdr_buf() { return mdr_; }
  int32_t *mbsel_buf() { return mbsel_; }
  int32_t *mcpos_buf() { return mcpos_; }
  void set_mtp_batch_regs(Seq &s, int pos, int R);
  void set_mtp_chain_regs(Seq &s, int pos);
  int32_t *vtok_buf() { return vtok_; }
  int32_t *mpos_buf() { return mpos_; }
  int32_t *msel_buf() { return msel_; }

 private:
  std::map<std::string, std::unique_ptr<Graph>> mgraphs_;

  // weights
  struct AttnW { Lin qkv, o; const float *qn, *kn; };
  struct DnW { Lin in, out; const float *convw, *gate, *gnorm; };
  struct LayerW { const float *in_norm, *post_norm; AttnW a; DnW d; Lin gu, down; };
  std::vector<LayerW> lw_;
  LayerW mtpw_;
  const float *mtp_enorm_ = nullptr, *mtp_hnorm_ = nullptr, *mtp_norm_ = nullptr;
  Lin mtp_fc_;
  Lin lm_head_;
  const void *embed_ = nullptr;
  int embed_dt_ = NPU_DT_BF16;
  const float *final_norm_ = nullptr;

  // scratch (rows = Mmax)
  int64_t Pmax_ = 0, Tmax_ = 0, Lmax_ = 0;
  float *h_ = nullptr, *ef_ = nullptr, *proj_ = nullptr, *conv_ = nullptr, *pack_ = nullptr;
  float *qn_ = nullptr, *kn_ = nullptr, *ao_ = nullptr, *go_ = nullptr, *hf_ = nullptr;
  float *aog_ = nullptr;
  int8_t *vq_ = nullptr;  // --v-layout nk: this step's quantised V rows before the transposed writes  // grouped verify attention output, [head][t][D] per sequence (emit_attn)
  // kv_rot: per-head Hadamard H (D x D, orthonormal, symmetric) and the rotated q / k / v / attention output
  float *had_ = nullptr, *qr_ = nullptr, *kr_ = nullptr, *vr_ = nullptr, *ar_ = nullptr;
  float *S_ = nullptr, *cs_ = nullptr, *rope_ = nullptr;
  uint16_t *emb_ = nullptr, *qs_ = nullptr;
  float *ps_ = nullptr;  // P' block scales: f32 (p * v_scale / 127 is far below the fp16 normal range at long context)
  int8_t *q8_ = nullptr, *p8_ = nullptr;
  // MTP buffers
  float *mh_ = nullptr, *mhid_ = nullptr, *msel_h_ = nullptr;
  int32_t *vtok_ = nullptr, *mtok_ = nullptr, *mpos_ = nullptr, *msel_ = nullptr;
  int32_t *mdr_ = nullptr, *mbsel_ = nullptr, *mcpos_ = nullptr;  // batched drafting (mtp_batch_graph)
  // Gated-DeltaNet MXU mapping scratch
  float *sc_ = nullptr, *up_ = nullptr, *do_ = nullptr, *gam_ = nullptr, *bet_ = nullptr, *cum_ = nullptr,
        *ecum_ = nullptr, *dm_ = nullptr, *qk_ = nullptr, *kb_ = nullptr, *kbe_ = nullptr, *qe_ = nullptr, *w_ = nullptr,
        *vb_ = nullptr, *u_ = nullptr, *och_ = nullptr, *kdT_ = nullptr, *big_ = nullptr, *xt_ = nullptr,
        *ident_ = nullptr, *gtmp_ = nullptr;
  int sdt() const { return o_.gdn_f16 ? NPU_DT_F16 : NPU_DT_F32; }  // DeltaNet state storage
  int64_t sb() const { return o_.gdn_f16 ? 2 : 4; }
  int64_t pack_stride() const { return o_.gdn_vxu ? 2 * (c.Dk + 1) : 2 * c.Dk + 8; }
  void emit_dn_chunked(Graph &g, int di, int T, Seq &s, int st_reg, float *pkb, bool defer, int64_t r0 = 0);
  // deferred-verify buffers (per DeltaNet layer) and the post-acceptance fix-up graph
  // packL_ [layer][MP_ rows] of pack_; per (layer, sequence) blocks of the chunk's exp(cum) [Hv][TD_], decay mask
  // [Hv][TD_][TD_] and V' [Hv][TD_][Dv] (T = k + 1 tokens in one chunk of TD_ = the next power of two >= max_draft + 1
  // rows: a padded row only feeds outputs that are discarded; rows of the M-row buffers have MP_ - Mmax_ rows of slack)
  float *packL_ = nullptr, *dmL_ = nullptr, *ecL_ = nullptr, *uL_ = nullptr;
  int64_t TD_ = 1, MP_ = 0, OR_ = 0;  // OR_: rows of och_ (a prefill chunk or a batched verify's B x T rows)
  // batched deferred verify (emit_dn_defer): per (sequence, head) blocks of TD_ rows, every op batched over B x Hv
  float *gamB_ = nullptr, *betB_ = nullptr, *cumB_ = nullptr, *kbB_ = nullptr, *vbB_ = nullptr, *kbeB_ = nullptr,
        *qkB_ = nullptr, *bigB_ = nullptr, *xtB_ = nullptr, *wqB_ = nullptr, *xB_ = nullptr, *ochB_ = nullptr,
        *kdB_ = nullptr, *fxe_ = nullptr, *fxd_ = nullptr, *aqB_ = nullptr, *pqB_ = nullptr, *fB_ = nullptr, *yB_ = nullptr,
        *dgB_ = nullptr, *gB_ = nullptr;
  // --dn-lazy: pending k d rows [layer][sequence][head][TD][Dk] and decay [layer][sequence][head]; scratch for the
  // chunk's [k ; k d] rows, the correction coefficients, the fold's A rows and its beta.  uL_ keeps two halves per pair
  // (V' of the pending step at row 0, of the next at row T): uPS_ floats per (sequence, head) pair
  float *pkdL_ = nullptr, *peL_ = nullptr, *kB2_ = nullptr, *ccB_ = nullptr, *foldA_ = nullptr, *fxe2_ = nullptr;
  int64_t uPS_ = 0, lazyR_ = 1, PQ_ = 0;  // --dn-lazy: uL_ floats per pair, R, pqB_ row stride
  int shp_emit_ = 0;   // step_graph mode bit 8: the batch shares this many leading KV positions (emit_attn)
  int8_t *p8sh_ = nullptr;   // --shared-prefix: the batch's scores, P' and P' scales, [KV head][sequence][G T][Lmax]
  float *Ssh_ = nullptr, *pssh_ = nullptr;
  int shared_prefix_ok(const std::vector<int> &sids, int T) const;
  int lazy_emit_ = 0;  // step_graph mode bits 6-7: the verify corrects its state product with this many pending updates
  int32_t *fxidx_ = nullptr;  // fix-up: per (sequence, head) the row (sequence, head, n - 1) of the layer's blocks
  void emit_dn_defer(Graph &g, const LayerW &w, int di, int T, const std::vector<Seq *> &ss);
  Graph &fixup_graph(int s0, int B, int T);
  Graph &lazy_flush_graph(int si, int T, int p);  // --dn-lazy: fold sequence si's p pending updates into its state
  int lazy_prep(const std::vector<int> &sids, int T, bool deferred_step);  // flush as needed; the batch's pending count
  bool deferred(int T) const { return !o_.gdn_vxu && o_.gdn_deferred && T > 1 && T <= TD_ && TD_ <= 64; }
  // this layer's conv output is pre-SiLU: the verify step's readers apply it (L2NORM_SILU, SILU_MUL)
  bool silu_late_ = false;

  // per-sequence memory geometry
  int64_t k_layer_ = 0, ks_layer_ = 0, v_layer_ = 0, vs_layer_ = 0;  // bytes per attention layer
  // batched decode of more sequences than the P-register file holds (> 7): every sequence shares register bank 0
  // and its attention starts with LOADRs of {len, cofs, kw, ksw, vw, vsw} for that layer from this table
  // [max_seqs][rtab_E_][6] (entries: the attention layers, then with MTP the batched-draft pass and its chain
  // steps), which decode() / verify_seqs() fill each step; set while such a graph is built.  Its DeltaNet layers
  // LOADR the state pointer from stab_ [max_seqs][n_dn] and the conv-shift source from ctab_ [max_seqs].
  uint64_t *rtab_ = nullptr, *stab_ = nullptr, *ctab_ = nullptr;
  int64_t rtab_E_ = 0;
  bool rtab_emit_ = false;
  int rtab_mtp_ = -1;  // >= 0 while an MTP pass is emitted: its table entry (n_attn + rtab_mtp_)
  static constexpr int RTAB_W = 10;  // u64 per table entry: len, cofs, kw, ksw, vw, vsw (+ MTP window read bases k, ks, v, vs)
  uint64_t *rtab_at(int b, int64_t a) const { return rtab_ + ((int64_t)b * rtab_E_ + a) * RTAB_W; }
  int64_t dn_layer_ = 0, dn_slot_ = 0, dn_state_ = 0, win_layer_ = 0, pwin_layer_ = 0;
  char *pwin_ = nullptr;  // shared conv window of prefill chunks longer than TD_ rows [layer][3 + Tmax][C]
  int n_slots_ = 1;
  char *dn_all_ = nullptr, *win_all_ = nullptr;
  float *dn_addr(int seq, int slot, int layer) const {
    return reinterpret_cast<float *>(dn_all_ + layer * dn_layer_ + slot * dn_slot_ + seq * dn_state_);
  }

  void alloc_seq(Seq &s);

  // graph builders
  void emit_embed(Graph &g, int64_t M, const int32_t *tok, float *dst);
  Act norm_act(Graph &g, const float *src, int64_t ld_src, int64_t M, const float *w, bool want_int);
  void emit_attn(Graph &g, const LayerW &w, int aidx, float *res, int64_t M, int T, const std::vector<Seq *> &ss,
                 const std::vector<std::array<int, 6>> &regs, bool causal, bool rowwise = false);
  void emit_dn(Graph &g, const LayerW &w, int didx, int64_t M, int T, const std::vector<Seq *> &ss,
               const std::vector<int> &st_regs, bool inplace, bool bat = false, bool slot0 = false);
  void emit_mlp(Graph &g, const LayerW &w, float *res, int64_t M);
  void emit_mtp(Graph &g, int si, int64_t R, const float *hid_in, const int32_t *tok_in, const int32_t *pos_in,
                const std::array<int, 6> &regs, bool causal, const int32_t *sel, int32_t *draft_out);
  void emit_mtp(Graph &g, const std::vector<Seq *> &ss, int64_t T, const float *hid_in, const int32_t *tok_in,
                const int32_t *pos_in, const std::vector<std::array<int, 6>> &regs, bool causal, const int32_t *sel,
                int32_t *draft_out);
};

// engine for the architecture in the model file (qwen3_5, gemma4)
std::unique_ptr<Engine> make_engine(const NlModel &m, const EngineOpts &o);

}  // namespace nl
