#include "generate.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "npu_runtime.h"

namespace nl {

static double now_s() {
#if defined(NPU_BAREMETAL)
  uint64_t c;  // bare metal: cycles at a nominal 1 GHz
  asm volatile("rdcycle %0" : "=r"(c));
  return (double)c * 1e-9;
#else
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

bool is_eos(const Engine &e, int32_t t) { return e.is_eos(t); }

std::vector<int32_t> gen_greedy(Engine &e, int si, const std::vector<int32_t> &prompt, int n, GenStats &st,
                                const TokenCb &cb) {
  std::vector<int32_t> out;
  const npurt::Perf pp0 = npurt::perf_read();
  double t0 = now_s();
  int32_t y = e.prefill(si, prompt);
  st.prompt_tokens += (int)prompt.size();
  double t1 = now_s();
  const npurt::Perf p0 = npurt::perf_read();
  st.prefill_s += t1 - t0;
  st.add_npu_prefill(p0 - pp0);
  const uint64_t e0 = e.exec_count, d0 = e.desc_count;
  while ((int)out.size() < n) {
    out.push_back(y);
    if (cb) cb(y);
    if (is_eos(e, y) || (int)out.size() >= n) break;
    auto r = e.decode({si}, {y});
    st.steps++;
    y = r[0];
  }
  st.decode_s += now_s() - t1;
  st.add_npu_perf(npurt::perf_read() - p0);
  st.execs += e.exec_count - e0;
  st.descs += e.desc_count - d0;
  st.gen_tokens += (int)out.size();
  return out;
}

// Speculative decoding with the Qwen3.5 MTP head (k drafts per round).
//   round: verify [x_p, d_1..d_k] (T = k+1) -> accept n drafts + bonus token;
//          DeltaNet state = slot n, conv window shifted by n+1, KV length p+n+1;
//          MTP batch over the k+1 verified rows (row n selected) + k-1 chained
//          drafts -> next d_1..d_k (one graph execution).
// NL_STEP_LOG=<file>: per verify step, the tokens each sequence gained, and every sequence's token ids (JSON)
static void write_step_log(int k, const std::vector<std::vector<int>> &step_log,
                           const std::vector<std::vector<int32_t>> &out) {
  const char *lp = getenv("NL_STEP_LOG");
  FILE *f = lp ? fopen(lp, "w") : nullptr;
  if (!f) return;
  const size_t B = out.size();
  fprintf(f, "{\"B\": %zu, \"k\": %d, \"steps\": [", B, k);
  for (size_t i = 0; i < step_log.size(); i++) {
    fprintf(f, "%s[", i ? ", " : "");
    for (size_t b = 0; b < B; b++) fprintf(f, "%s%d", b ? "," : "", step_log[i][b]);
    fprintf(f, "]");
  }
  fprintf(f, "], \"ids\": [");
  for (size_t b = 0; b < B; b++) {
    fprintf(f, "%s[", b ? ", " : "");
    for (size_t j = 0; j < out[b].size(); j++) fprintf(f, "%s%d", j ? "," : "", out[b][j]);
    fprintf(f, "]");
  }
  fprintf(f, "]}\n");
  fclose(f);
}

std::vector<int32_t> gen_spec_mtp(Qwen35 &e, int si, const std::vector<int32_t> &prompt, int n, int k, GenStats &st,
                                  const TokenCb &cb) {
  if (k < 1 || k > e.opts().max_draft) throw std::runtime_error("bad draft length");
  Seq &s = e.seq(si);
  std::vector<int32_t> out;
  st.accept_hist.assign((size_t)k + 1, 0);
  const npurt::Perf pp0 = npurt::perf_read();
  double t0 = now_s();
  int32_t y = e.prefill(si, prompt, nullptr, true);
  st.prompt_tokens += (int)prompt.size();
  int32_t *vt = e.vtok_buf(), *mpos = e.mpos_buf(), *msel = e.msel_buf();
  msel[1] = 0;
  // first chain: d_1 already in vtok[1] (prefill MTP pass, last row); chained d_2..d_k
  if (k > 1) {
    for (int j = 1; j < k; j++) mpos[j - 1] = s.pos - 1 + j;
    e.set_mtp_chain_regs(s, s.pos);
    e.run(e.mtp_graph(0, true, k));
  }
  double t1 = now_s();
  const npurt::Perf p0 = npurt::perf_read();
  st.prefill_s += t1 - t0;
  st.add_npu_prefill(p0 - pp0);
  const uint64_t e0 = e.exec_count, d0 = e.desc_count;
  out.push_back(y);
  if (cb) cb(y);
  std::vector<std::vector<int>> step_log;  // tokens gained per verify step (NL_STEP_LOG)
  while ((int)out.size() < n && !is_eos(e, y)) {
    const int p = s.pos;
    vt[0] = y;
    std::vector<int32_t> toks(vt, vt + k + 1);
    auto g = e.verify(si, toks);
    st.steps++;
    int na = 0;
    while (na < k && toks[(size_t)na + 1] == g[(size_t)na]) na++;
    if (getenv("NPULLM_DEBUG_SPEC")) {
      fprintf(stderr, "[spec] p=%d drafts", p);
      for (int j = 1; j <= k; j++) fprintf(stderr, " %d", toks[(size_t)j]);
      fprintf(stderr, " | target");
      for (int j = 0; j <= k; j++) fprintf(stderr, " %d", g[(size_t)j]);
      fprintf(stderr, " | n=%d\n", na);
    }
    st.draft_tokens += k;
    st.accepted += na;
    st.accept_hist[(size_t)na]++;
    e.commit(si, na + 1, k + 1);
    s.hist.insert(s.hist.end(), toks.begin(), toks.begin() + na + 1);
    // emitted: d_1..d_na then bonus g[na]
    const size_t before = out.size();
    bool stop = false;
    for (int j = 0; j <= na && !stop; j++) {
      int32_t t = j < na ? toks[(size_t)j + 1] : g[(size_t)na];
      out.push_back(t);
      if (cb) cb(t);
      if (is_eos(e, t) || (int)out.size() >= n) stop = true;
    }
    step_log.push_back({(int)(out.size() - before)});
    y = g[(size_t)na];
    if (stop) break;
    // next drafts: MTP batch over the k+1 verified rows (hf, amax), then the chain
    for (int i = 0; i <= k; i++) mpos[i] = p + i;
    for (int j = 1; j < k; j++) mpos[k + 1 + j - 1] = s.pos - 1 + j;
    msel[0] = na;
    e.set_mtp_batch_regs(s, p, k + 1);
    e.set_mtp_chain_regs(s, s.pos);
    Graph &mg = e.mtp_graph(k + 1, true, k);
    e.run(mg);
    s.mtp_pos = s.pos;
  }
  st.decode_s += now_s() - t1;
  st.add_npu_perf(npurt::perf_read() - p0);
  st.execs += e.exec_count - e0;
  st.descs += e.desc_count - d0;
  if ((int)out.size() > n) out.resize((size_t)n);
  st.gen_tokens += (int)out.size();
  write_step_log(k, step_log, {out});
  return out;
}

// prompt-lookup drafting: continuation of the most recent earlier occurrence of
// the longest matching suffix n-gram (n = max_ngram .. 1)
static std::vector<int32_t> ngram_draft(const std::vector<int32_t> &h, int k, int max_ngram) {
  const int L = (int)h.size();
  for (int ng = std::min(max_ngram, L - 1); ng >= 1; ng--) {
    for (int start = L - ng - 1; start >= 0; start--) {
      bool eq = true;
      for (int i = 0; i < ng && eq; i++) eq = h[(size_t)(start + i)] == h[(size_t)(L - ng + i)];
      if (!eq) continue;
      std::vector<int32_t> d;
      for (int i = start + ng; i < L && (int)d.size() < k; i++) d.push_back(h[(size_t)i]);
      if (!d.empty()) return d;
    }
  }
  return {};
}

std::vector<int32_t> gen_spec_ngram(Engine &e, int si, const std::vector<int32_t> &prompt, int n, int k, GenStats &st,
                                    const TokenCb &cb, int max_ngram) {
  if (k < 1 || k > e.opts().max_draft) throw std::runtime_error("bad draft length");
  Seq &s = e.seq(si);
  std::vector<int32_t> out;
  st.accept_hist.assign((size_t)k + 1, 0);
  const npurt::Perf pp0 = npurt::perf_read();
  double t0 = now_s();
  int32_t y = e.prefill(si, prompt);
  st.prompt_tokens += (int)prompt.size();
  double t1 = now_s();
  const npurt::Perf p0 = npurt::perf_read();
  st.prefill_s += t1 - t0;
  st.add_npu_prefill(p0 - pp0);
  const uint64_t e0 = e.exec_count, d0 = e.desc_count;
  out.push_back(y);
  if (cb) cb(y);
  while ((int)out.size() < n && !is_eos(e, y)) {
    std::vector<int32_t> h = s.hist;
    h.push_back(y);
    std::vector<int32_t> d = ngram_draft(h, k, max_ngram);
    std::vector<int32_t> toks{y};
    toks.insert(toks.end(), d.begin(), d.end());
    const int T = (int)toks.size();
    auto g = e.verify(si, toks);
    st.steps++;
    int na = 0;
    while (na < T - 1 && toks[(size_t)na + 1] == g[(size_t)na]) na++;
    st.draft_tokens += T - 1;
    st.accepted += na;
    st.accept_hist[(size_t)na]++;
    e.commit(si, na + 1, T);
    s.hist.insert(s.hist.end(), toks.begin(), toks.begin() + na + 1);
    bool stop = false;
    for (int j = 0; j <= na && !stop; j++) {
      int32_t t = j < na ? toks[(size_t)j + 1] : g[(size_t)na];
      out.push_back(t);
      if (cb) cb(t);
      if (is_eos(e, t) || (int)out.size() >= n) stop = true;
    }
    y = g[(size_t)na];
    if (stop) break;
  }
  st.decode_s += now_s() - t1;
  st.add_npu_perf(npurt::perf_read() - p0);
  st.execs += e.exec_count - e0;
  st.descs += e.desc_count - d0;
  if ((int)out.size() > n) out.resize((size_t)n);
  st.gen_tokens += (int)out.size();
  return out;
}

// Batched speculative decoding with the MTP head: every sequence drafts k tokens, one verify step checks all of them
// (k + 1 rows per sequence), each sequence accepts its own prefix. A sequence's tokens equal its greedy decode.
std::vector<std::vector<int32_t>> gen_batch_mtp(Qwen35 &e, const std::vector<std::vector<int32_t>> &prompts, int n,
                                                int k, GenStats &st) {
  const int B = (int)prompts.size(), T = k + 1;
  if (B > e.max_seqs()) throw std::runtime_error("batch larger than --seqs");
  if (k < 1 || k > e.opts().max_draft) throw std::runtime_error("bad draft length");
  std::vector<std::vector<int32_t>> out((size_t)B), drafts((size_t)B, std::vector<int32_t>((size_t)k));
  std::vector<int32_t> y((size_t)B);
  std::vector<int> sids;
  st.accept_hist.assign((size_t)k + 1, 0);
  int32_t *vt = e.vtok_buf(), *mpos = e.mpos_buf(), *msel = e.msel_buf();
  const npurt::Perf pp0 = npurt::perf_read();
  double t0 = now_s();
  for (int b = 0; b < B; b++) {
    sids.push_back(b);
    Seq &s = e.seq(b);
    y[(size_t)b] = e.prefill(b, prompts[(size_t)b], nullptr, true);  // d_1 of this sequence in vtok[1]
    st.prompt_tokens += (int)prompts[(size_t)b].size();
    msel[1] = 0;
    if (k > 1) {
      for (int j = 1; j < k; j++) mpos[j - 1] = s.pos - 1 + j;
      e.set_mtp_chain_regs(s, s.pos);
      e.run(e.mtp_graph(0, true, k, b));
    }
    for (int j = 0; j < k; j++) drafts[(size_t)b][(size_t)j] = vt[j + 1];
  }
  double t1 = now_s();
  const npurt::Perf p0 = npurt::perf_read();
  st.prefill_s += t1 - t0;
  st.add_npu_prefill(p0 - pp0);
  const uint64_t e0 = e.exec_count, d0 = e.desc_count;
  e.trace_tag = "decode";
  std::vector<bool> done((size_t)B, false);
  for (int b = 0; b < B; b++) {
    out[(size_t)b].push_back(y[(size_t)b]);
    if (is_eos(e, y[(size_t)b]) || (int)out[(size_t)b].size() >= n) done[(size_t)b] = true;
  }
  std::vector<std::vector<int>> step_log;  // NL_STEP_LOG
  std::vector<int32_t> toks((size_t)B * T);
  const char *sd = getenv("NL_MTP_SEQ_DRAFT");
  const bool seq_draft = sd && atoi(sd) != 0;
  while (true) {
    bool all = true;
    for (int b = 0; b < B; b++) all = all && done[(size_t)b];
    if (all) break;
    // finished sequences keep verifying (outputs ignored) so the graph stays the same
    std::vector<int> p((size_t)B);
    for (int b = 0; b < B; b++) {
      p[(size_t)b] = e.seq(b).pos;
      toks[(size_t)b * T] = y[(size_t)b];
      for (int j = 0; j < k; j++) toks[(size_t)b * T + 1 + j] = drafts[(size_t)b][(size_t)j];
    }
    auto g = e.verify_seqs(sids, toks, T);
    st.steps++;
    std::vector<int> na((size_t)B), nc((size_t)B);
    for (int b = 0; b < B; b++) {
      int a = 0;
      while (a < k && toks[(size_t)b * T + a + 1] == g[(size_t)b * T + a]) a++;
      na[(size_t)b] = a;
      nc[(size_t)b] = a + 1;
    }
    e.commit_seqs(sids, nc, T);  // deferred DeltaNet verify: one fix-up graph for all sequences
    std::vector<int> got((size_t)B, 0);  // tokens each sequence gained this step (NL_STEP_LOG)
    for (int b = 0; b < B; b++) {
      const int a = na[(size_t)b];
      Seq &s = e.seq(b);
      s.hist.insert(s.hist.end(), toks.begin() + (int64_t)b * T, toks.begin() + (int64_t)b * T + a + 1);
      y[(size_t)b] = g[(size_t)b * T + a];
      if (done[(size_t)b]) continue;
      const size_t before = out[(size_t)b].size();
      st.draft_tokens += k;
      st.accepted += a;
      st.accept_hist[(size_t)a]++;
      for (int j = 0; j <= a && !done[(size_t)b]; j++) {
        int32_t t = j < a ? toks[(size_t)b * T + j + 1] : g[(size_t)b * T + a];
        out[(size_t)b].push_back(t);
        if (is_eos(e, t) || (int)out[(size_t)b].size() >= n) done[(size_t)b] = true;
      }
      got[(size_t)b] = (int)(out[(size_t)b].size() - before);
    }
    step_log.push_back(got);
    // next drafts: one graph for all sequences (MTP pass over the B x (k+1) verified rows, row na[b] of each
    // selected, k-1 chained passes of B rows) or, with NL_MTP_SEQ_DRAFT=1, one graph per sequence
    if (!seq_draft) {
      int32_t *mbsel = e.mbsel_buf(), *mcpos = e.mcpos_buf(), *mdr = e.mdr_buf();
      for (int b = 0; b < B; b++) {
        Seq &s = e.seq(b);
        for (int i = 0; i <= k; i++) mpos[b * T + i] = p[(size_t)b] + i;
        for (int j = 1; j < k; j++) mcpos[(j - 1) * B + b] = s.pos - 1 + j;
        mbsel[b] = b * T + na[(size_t)b];
        e.set_mtp_table(b, s, p[(size_t)b], T, k);
      }
      e.run(e.mtp_batch_graph(0, B, T, k));
      for (int b = 0; b < B; b++) {
        e.seq(b).mtp_pos = e.seq(b).pos;
        for (int j = 0; j < k; j++) drafts[(size_t)b][(size_t)j] = mdr[j * B + b];
      }
      continue;
    }
    for (int b = 0; b < B; b++) {
      Seq &s = e.seq(b);
      for (int i = 0; i <= k; i++) mpos[i] = p[(size_t)b] + i;
      for (int j = 1; j < k; j++) mpos[k + 1 + j - 1] = s.pos - 1 + j;
      msel[0] = na[(size_t)b];
      msel[1] = 0;
      e.set_mtp_batch_regs(s, p[(size_t)b], T);
      e.set_mtp_chain_regs(s, s.pos);
      e.run(e.mtp_graph(T, true, k, b, b * T));
      s.mtp_pos = s.pos;
      for (int j = 0; j < k; j++) drafts[(size_t)b][(size_t)j] = vt[j + 1];
    }
  }
  st.decode_s += now_s() - t1;
  st.add_npu_perf(npurt::perf_read() - p0);
  st.execs += e.exec_count - e0;
  st.descs += e.desc_count - d0;
  for (auto &o : out) {
    if ((int)o.size() > n) o.resize((size_t)n);
    st.gen_tokens += (int)o.size();
  }
  write_step_log(k, step_log, out);
  return out;
}

std::vector<std::vector<int32_t>> gen_batch(Engine &e, const std::vector<std::vector<int32_t>> &prompts, int n,
                                            GenStats &st) {
  const int B = (int)prompts.size();
  if (B > e.max_seqs()) throw std::runtime_error("batch larger than --seqs");
  std::vector<std::vector<int32_t>> out((size_t)B);
  std::vector<int32_t> y((size_t)B);
  std::vector<int> sids;
  const npurt::Perf pp0 = npurt::perf_read();
  double t0 = now_s();
  for (int b = 0; b < B; b++) {
    sids.push_back(b);
    y[(size_t)b] = e.prefill(b, prompts[(size_t)b]);
    st.prompt_tokens += (int)prompts[(size_t)b].size();
  }
  double t1 = now_s();
  const npurt::Perf p0 = npurt::perf_read();
  st.prefill_s += t1 - t0;
  st.add_npu_prefill(p0 - pp0);
  const uint64_t e0 = e.exec_count, d0 = e.desc_count;
  e.trace_tag = "decode";
  std::vector<bool> done((size_t)B, false);
  for (int it = 0; it < n; it++) {
    bool all = true;
    for (int b = 0; b < B; b++) {
      if (done[(size_t)b]) continue;
      out[(size_t)b].push_back(y[(size_t)b]);
      if (is_eos(e, y[(size_t)b]) || (int)out[(size_t)b].size() >= n) done[(size_t)b] = true;
      else all = false;
    }
    if (all) break;
    // finished sequences keep running (their outputs are ignored) so the graph stays static
    y = e.decode(sids, y);
    st.steps++;
  }
  st.decode_s += now_s() - t1;
  st.add_npu_perf(npurt::perf_read() - p0);
  st.execs += e.exec_count - e0;
  st.descs += e.desc_count - d0;
  for (auto &o : out) st.gen_tokens += (int)o.size();
  return out;
}

}  // namespace nl
