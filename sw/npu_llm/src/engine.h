// npu-llm inference engine: model state, captured step graphs, execution.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "fileio.h"
#include "graph.h"

namespace nl {

enum WFmt { WF_F32 = 0, WF_BF16, WF_Q8, WF_Q4 };
const char *wfmt_name(WFmt f);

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
  bool kv8 = true;        // int8 KV cache (else bf16)
  bool mtp = false;       // allocate / run the MTP head
};

// Per-sequence recurrent state bookkeeping
struct Seq {
  int pos = 0;    // tokens in the cache (next position)
  int shift = 0;  // conv-window rows owed by the last step
  int slot = 0;   // DeltaNet state slot holding the current state
  int mtp_pos = 0;
  std::vector<int32_t> hist;  // all tokens (prompt + generated)
  // memory
  void *k = nullptr, *ks = nullptr, *v = nullptr, *vs = nullptr;  // attention caches (all attn layers)
  float *dn = nullptr;   // DeltaNet state slots [slot][layer][Hv][Dv][Dk+1]
  float *win = nullptr;  // conv windows [layer][3+Tmax][C]
  void *mk = nullptr, *mks = nullptr, *mv = nullptr, *mvs = nullptr;  // MTP KV cache
};

// P-register map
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

class Qwen35 {
 public:
  Qwen35(const NlModel &m, const EngineOpts &o);
  ~Qwen35();

  // ---- model description
  struct Cfg {
    int64_t H, L, V, I, Hq, Hkv, D, rot, Hk, Hv, Dk, Dv, C;  // C = conv channels
    double theta, eps;
    bool tie, has_mtp;
    std::vector<int> eos;
    std::vector<bool> is_full;
    int n_attn = 0, n_dn = 0;
    std::vector<int> sub;  // index among its kind
  } c;
  WFmt wfmt = WF_F32;

  // ---- high-level ops (each = one or more graph executions)
  // Run the main model on `toks` for sequence s (prefill: chunks; all positions
  // appended).  Returns the greedy next token.  If logits != null, logits of
  // every position are stored there ([n, V], f32).
  int prefill(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr, bool mtp = false);
  // One decode step for sequences seqs[b] with input tokens toks[b]; returns argmax per sequence.
  std::vector<int32_t> decode(const std::vector<int> &seqs, const std::vector<int32_t> &toks,
                              std::vector<float> *logits = nullptr);
  // Verify step: run T = toks.size() tokens of sequence s (DeltaNet states kept per token);
  // returns the argmax of every position.  Call commit(s, n) afterwards.
  std::vector<int32_t> verify(int s, const std::vector<int32_t> &toks, std::vector<float> *logits = nullptr);
  void commit(int s, int n_accepted, int T);
  // MTP: draft k tokens after a verify/prefill (see generate.cc)
  void reset(int s);

  // ---- speculative decoding with the MTP head (B = 1); returns generated tokens
  struct SpecStats {
    int steps = 0, drafted = 0, accepted = 0, tokens = 0;
    std::vector<int> accept_hist;  // count of steps with n accepted drafts
  };

  // ---- tracing
  bool tracing = false;
  std::string trace_tag;
  std::vector<RunTrace> traces;
  void run(Graph &g);

  // public for generate.cc
  Graph &step_graph(const std::vector<int> &seqs, int T, int mode);
  Graph &mtp_graph(int R, bool chain_verify, int k);
  Graph &mtp_prefill_graph(int R);
  void set_seq_regs(int b, Seq &s, int T);
  void set_mtp_batch_regs(Seq &s, int pos, int R);
  void set_mtp_chain_regs(Seq &s, int pos);

  Seq &seq(int i) { return seqs_[i]; }
  int max_seqs() const { return (int)seqs_.size(); }
  const EngineOpts &opts() const { return o_; }
  int32_t *tok_buf() { return tok_; }
  int32_t *pos_buf() { return posb_; }
  int32_t *amax_buf() { return amax_; }
  float *logits_buf() { return logits_; }
  int32_t *vtok_buf() { return vtok_; }
  int32_t *mtok_buf() { return mtok_; }
  int32_t *mpos_buf() { return mpos_; }
  int32_t *msel_buf() { return msel_; }
  int32_t *mamax_buf() { return mamax_; }
  size_t arena_bytes() const { return arena_.used(); }
  uint64_t weight_bytes() const;

 private:
  const NlModel &m_;
  EngineOpts o_;
  Arena arena_;
  std::vector<Seq> seqs_;
  std::map<StepKey, std::unique_ptr<Graph>> graphs_;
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
  int64_t Mmax_ = 0, Kmax_ = 0, Pmax_ = 0, Tmax_ = 0, Lmax_ = 0;
  float *h_ = nullptr, *ef_ = nullptr, *proj_ = nullptr, *conv_ = nullptr, *pack_ = nullptr;
  float *qn_ = nullptr, *kn_ = nullptr, *ao_ = nullptr, *go_ = nullptr, *hf_ = nullptr, *xf_ = nullptr;
  float *S_ = nullptr, *cs_ = nullptr, *rope_ = nullptr, *logits_ = nullptr;
  uint16_t *emb_ = nullptr, *xs_ = nullptr, *qs_ = nullptr, *ps_ = nullptr;
  int8_t *xq_ = nullptr, *q8_ = nullptr, *p8_ = nullptr;
  int32_t *tok_ = nullptr, *posb_ = nullptr, *amax_ = nullptr;
  // MTP buffers
  float *mh_ = nullptr, *mhid_ = nullptr, *msel_h_ = nullptr;
  int32_t *vtok_ = nullptr, *mtok_ = nullptr, *mpos_ = nullptr, *msel_ = nullptr, *mamax_ = nullptr;
  int64_t logit_rows_ = 0;

  // per-sequence memory geometry
  int64_t k_layer_ = 0, ks_layer_ = 0, v_layer_ = 0, vs_layer_ = 0;  // bytes per attention layer
  int64_t dn_layer_ = 0, dn_slot_ = 0, win_layer_ = 0;
  int n_slots_ = 1;

  Lin lin(const std::string &name) const;
  const float *f32(const std::string &name) const;
  void alloc_seq(Seq &s);

  // graph builders
  void emit_embed(Graph &g, int64_t M, const int32_t *tok, float *dst);
  Act norm_act(Graph &g, const float *src, int64_t ld_src, int64_t M, const float *w, bool want_int);
  void linear(Graph &g, const Lin &W, int64_t M, const Act &a, float *out, int64_t ldc, bool accum);
  void emit_attn(Graph &g, const LayerW &w, int aidx, float *res, int64_t M, int T, const std::vector<Seq *> &ss,
                 const std::vector<std::array<int, 6>> &regs, bool causal);
  void emit_dn(Graph &g, const LayerW &w, int didx, int64_t M, int T, const std::vector<Seq *> &ss,
               const std::vector<int> &st_regs, bool inplace);
  void emit_mlp(Graph &g, const LayerW &w, float *res, int64_t M);
  void emit_head(Graph &g, const float *hsrc, int64_t nrows, int64_t ld_rows, int32_t *amax_out, float *logits_out);
  void emit_mtp(Graph &g, int64_t R, const float *hid_in, const int32_t *tok_in, const int32_t *pos_in,
                const std::array<int, 6> &regs, bool causal, const int32_t *sel, int32_t *draft_out);
};

}  // namespace nl
