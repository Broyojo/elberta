// npu-llm: native LLM inference on the edge-LLM SoC NPU (Xnpu descriptors).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "engine.h"
#include "fileio.h"
#include "generate.h"
#include "json.h"
#include "npu_host.h"
#include "npu_runtime.h"
#include "tiles.h"
#include "tokenizer.h"

using namespace nl;

static void usage() {
  fprintf(stderr,
          "usage: npu-llm <model.npullm> [options]\n"
          "  input:   --prompt TEXT | --prompt-file F [--chat] | --prompt-ids 1,2,3 | --ids-file FILE | --prompts-file FILE (one per line)\n"
          "  decode:  -n N  --spec none|mtp|ngram  --k K  --draft-vocab N  --mtp-window W  --shared-prefix N  --[no-]dn-lazy  --dn-lazy-r R  --batch B  --ngram N\n"
          "  memory:  --ctx N  --chunk N  --kv int8|int4|bf16|f32 [--kv-rot 0|1 (Hadamard rotation of q/k/v; default on for int4)]  --gdn mxu|mxu-slots|vxu (DeltaNet recurrence mapping)\n"
          "  host:    --threads N\n"
          "  tiles:   --tiles T (tensor-parallel over T NPU tiles, one per hart; WAITR/STORER barriers)\n"
          "  output:  --json FILE (stats)  --trace-dir DIR (descriptor traces of selected steps)\n"
          "           --trace-skip-prefill  --trace-tokens N (default 6)  --trace-max N (traced graph runs)\n"
          "  validation: --eval-logits FILE (teacher-forced logits of --ids-file, raw f32 [n,V])\n"
          "              --vmode prefill|decode|verify  --split P (tokens prefilled before decode/verify)\n");
}

static std::vector<int32_t> parse_ids(const std::string &s) {
  std::vector<int32_t> v;
  const char *p = s.c_str();
  while (*p) {
    while (*p && !(*p == '-' || (*p >= '0' && *p <= '9'))) p++;
    if (!*p) break;
    char *e;
    long x = strtol(p, &e, 10);
    v.push_back((int32_t)x);
    p = e;
  }
  return v;
}

static double now_s() {
#if defined(NPU_BAREMETAL)
  uint64_t c;  // bare metal: cycles at a nominal 1 GHz
  asm volatile("rdcycle %0" : "=r"(c));
  return (double)c * 1e-9;
#else
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

static void write_traces(Engine &e, const std::string &dir, const std::string &prefix) {
  if (dir.empty() || e.traces.empty()) return;
  mkdir(dir.c_str(), 0755);
  for (size_t i = 0; i < e.traces.size(); i++) {
    const RunTrace &t = e.traces[i];
    std::string fn = dir + "/" + prefix + "_" + std::to_string(i) + "_" + t.graph + ".json";
    write_file(fn, t.to_json(true).dump(1));
    Json tt = t.totals();
    printf("trace %-40s %-28s descs=%5lld dram=%8.2f MB  int_macs=%8.1f M fp_macs=%8.1f M lane_ops=%8.1f M -> %s\n",
           t.graph.c_str(), t.tag.c_str(), (long long)tt["descriptors"].i64(), tt["dram_bytes"].num() / 1e6,
           tt["int_macs"].num() / 1e6, tt["fp_macs"].num() / 1e6, tt["vxu_lane_ops"].num() / 1e6, fn.c_str());
  }
}

int main(int argc, char **argv) {
  if (argc < 2) { usage(); return 1; }
  std::string model_path = argv[1];
  std::string prompt, prompt_ids, ids_file, prompts_file, spec = "none", json_out, trace_dir, eval_logits;
  int kv_rot = -1;  // -1: on for int4, off otherwise
  std::string vmode = "prefill", kv = "int8";
  bool chat = false, quiet = false;
  std::string gdn = "mxu", gdn_state = "f32", attn_scores = "f32", v_layout = "kn";
  long long draft_vocab = 0;
  int mtp_window = 0;
  int shared_prefix = 0;
  int dn_lazy_r = 2;
  int dn_lazy = -1;  // --dn-lazy / --no-dn-lazy; default: on for batches of 4 or more
  bool trace_skip_prefill = false, serve = false;
  int trace_tokens = 6, trace_max = 1000;
  int n = 32, k = 3, batch = 1, ctx = 4096, chunk = 64, threads = 0, split = -1, ngram = 3, ntiles = 1;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--prompt") prompt = next();
    else if (a == "--prompt-file") prompt = read_file(next());
    else if (a == "--chat") chat = true;
    else if (a == "--prompt-ids") prompt_ids = next();
    else if (a == "--ids-file") ids_file = next();
    else if (a == "--prompts-file") prompts_file = next();
    else if (a == "-n") n = atoi(next().c_str());
    else if (a == "--spec") spec = next();
    else if (a == "--k") k = atoi(next().c_str());
    else if (a == "--ngram") ngram = atoi(next().c_str());
    else if (a == "--batch") batch = atoi(next().c_str());
    else if (a == "--ctx") ctx = atoi(next().c_str());
    else if (a == "--chunk") chunk = atoi(next().c_str());
    else if (a == "--kv") kv = next();
    else if (a == "--kv-rot") kv_rot = std::stoi(next()) != 0 ? 1 : 0;
    else if (a == "--threads") threads = atoi(next().c_str());
    else if (a == "--tiles") ntiles = atoi(next().c_str());
    else if (a == "--json") json_out = next();
    else if (a == "--trace-dir") trace_dir = next();
    else if (a == "--trace-skip-prefill") trace_skip_prefill = true;
    else if (a == "--trace-tokens") trace_tokens = atoi(next().c_str());
    else if (a == "--trace-max") trace_max = atoi(next().c_str());
    else if (a == "--eval-logits") eval_logits = next();
    else if (a == "--vmode") vmode = next();
    else if (a == "--split") split = atoi(next().c_str());
    else if (a == "-q") quiet = true;
    else if (a == "--gdn") gdn = next();
    else if (a == "--gdn-state") gdn_state = next();
    else if (a == "--attn-scores") attn_scores = next();
    else if (a == "--v-layout") v_layout = next();
    else if (a == "--serve") serve = true;
    else if (a == "--draft-vocab") draft_vocab = atoll(next().c_str());
    else if (a == "--mtp-window") mtp_window = atoi(next().c_str());
    else if (a == "--shared-prefix") shared_prefix = atoi(next().c_str());
    else if (a == "--dn-lazy") dn_lazy = 1;
    else if (a == "--no-dn-lazy") dn_lazy = 0;
    else if (a == "--dn-lazy-r") dn_lazy_r = atoi(next().c_str());
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 1; }
  }
  try {
    if (threads > 0) npu_host_set_threads(threads);
    nl::set_tiles(ntiles);
    npurt::pin_process();  // before the first npu.setr: this thread stays on its hart's NPU
    double t0 = now_s();
    NlModel model(model_path);
    std::unique_ptr<Tokenizer> tok;
    if (model.has("tokenizer.json")) {
      const NlTensor &t = model.get("tokenizer.json");
      tok = std::make_unique<Tokenizer>(std::string((const char *)t.data, t.nbytes), model.config());
    }
    // ---- inputs
    std::vector<std::vector<int32_t>> prompts;
    if (!prompt_ids.empty()) prompts.push_back(parse_ids(prompt_ids));
    else if (!ids_file.empty()) prompts.push_back(parse_ids(read_file(ids_file)));
    else if (!prompts_file.empty()) {
      if (!tok) throw std::runtime_error("model has no tokenizer");
      std::string all = read_file(prompts_file);
      size_t p = 0;
      while (p < all.size()) {
        size_t e = all.find('\n', p);
        if (e == std::string::npos) e = all.size();
        std::string line = all.substr(p, e - p);
        if (!line.empty()) prompts.push_back(tok->encode(chat ? tok->chat(line) : line));
        p = e + 1;
      }
    } else if (!prompt.empty()) {
      if (!tok) throw std::runtime_error("model has no tokenizer");
      prompts.push_back(tok->encode(chat ? tok->chat(prompt) : prompt));
    } else if (!serve) throw std::runtime_error("no input (--prompt / --prompt-ids / --ids-file / --prompts-file)");
    if (prompts.empty()) prompts.push_back({});
    const size_t n0 = prompts.size();  // fewer prompts than sequences: cycle through them
    while ((int)prompts.size() < batch) prompts.push_back(prompts[prompts.size() % n0]);
    if (batch > 1) prompts.resize((size_t)batch);

    EngineOpts eo;
    eo.max_ctx = ctx;
    eo.prefill_chunk = chunk;
    eo.kv8 = kv == "int8" || kv == "int4";
    eo.kv4 = kv == "int4";
    eo.kv_rot = eo.kv8 && (kv_rot < 0 ? eo.kv4 : kv_rot != 0);
    eo.kv_f32 = kv == "f32";
    eo.gdn_vxu = gdn == "vxu";
    eo.gdn_f16 = gdn_state == "f16";
    eo.attn_s16 = attn_scores == "f16";
    eo.v_nk = v_layout == "nk";
    if (eo.gdn_f16 && eo.gdn_vxu) throw std::runtime_error("--gdn-state f16 needs --gdn mxu");
    eo.gdn_deferred = gdn != "mxu-slots";
    eo.draft_vocab = draft_vocab;
    eo.mtp_window = mtp_window;
    eo.shared_prefix = shared_prefix;
    eo.dn_lazy = dn_lazy >= 0 ? dn_lazy != 0 : batch >= 4;
    eo.dn_lazy_r = dn_lazy_r;
    eo.max_seqs = std::max(1, batch);
    eo.mtp = spec == "mtp";
    eo.max_draft = (spec == "none" && vmode != "verify") ? 0 : k;
    std::unique_ptr<Engine> ep = make_engine(model, eo);
    Engine &e = *ep;
    double t1 = now_s();
    if (!quiet)
      printf("npu-llm: %s\n  %s\n  weights=%s lm_head=%s kv=%s  weight bytes/token=%.1f MB  arena=%.1f MB  load %.2fs  (%s)\n",
             model_path.c_str(), e.describe().c_str(), wfmt_name(e.wfmt), model.config().gets("lm_head_type", "?").c_str(),
             kv.c_str(), e.weight_bytes() / 1e6, e.arena_bytes() / 1e6, t1 - t0,
             npu_host_is_emulated() ? "host emulation" : "NPU");
    e.trace_meta.set("model", model_path.substr(model_path.find_last_of('/') + 1));
    e.trace_meta.set("arch", e.arch);
    e.trace_meta.set("weights", wfmt_name(e.wfmt));
    e.trace_meta.set("lm_head", model.config().gets("lm_head_type", "?"));
    e.trace_meta.set("kv", kv);
    e.trace_meta.set("gdn", gdn);
    e.trace_meta.set("spec", spec);
    Json res = Json::object();
    res.set("model", model_path);
    res.set("weights", wfmt_name(e.wfmt));
    res.set("kv", kv);

    // ---- serve: multi-turn session on sequence 0.  stdin: one JSON per line
    //   {"append": [ids], "n": N}  -> stdout {"gen": [...], "text": "...", stats...}
    // KV caches / DeltaNet state persist; the last generated token is consumed
    // at the start of the next request.
    if (serve) {
      std::vector<int32_t> pending;
      std::string line;
      char buf[1 << 16];
      while (fgets(buf, sizeof buf, stdin)) {
        line = buf;
        while (!line.empty() && line.back() != '\n' && fgets(buf, sizeof buf, stdin)) line += buf;
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
        Json req = Json::parse(line);
        std::vector<int32_t> ids = pending;
        for (auto &x : req["append"].a) ids.push_back((int32_t)x.i64());
        if (req.has("text") && tok) {
          auto t = tok->encode(req["text"].str());
          ids.insert(ids.end(), t.begin(), t.end());
        }
        const int nmax = (int)req.geti("n", n);
        GenStats st;
        const uint64_t d0 = e.desc_count, x0 = e.exec_count;
        std::vector<int32_t> out;
        if (spec == "mtp") out = gen_spec_mtp(*dynamic_cast<Qwen35 *>(&e), 0, ids, nmax, k, st);
        else if (spec == "ngram") out = gen_spec_ngram(e, 0, ids, nmax, k, st, nullptr, ngram);
        else out = gen_greedy(e, 0, ids, nmax, st);
        pending.assign(out.end() - 1, out.end());
        Json r = Json::object();
        Json g = Json::array();
        for (int32_t t : out) g.push(Json(t));
        r.set("gen", g);
        if (tok) r.set("text", tok->decode(out));
        r.set("prompt_tokens", Json((int)ids.size()));
        r.set("gen_tokens", Json((int)out.size()));
        r.set("steps", Json(st.steps));
        r.set("draft_tokens", Json(st.draft_tokens));
        r.set("accepted", Json(st.accepted));
        r.set("decode_descs", Json(st.descs));
        r.set("decode_execs", Json(st.execs));
        r.set("total_descs", Json(e.desc_count - d0));
        r.set("total_execs", Json(e.exec_count - x0));
        r.set("prefill_s", Json(st.prefill_s));
        r.set("decode_s", Json(st.decode_s));
        r.set("context_len", Json(e.seq(0).pos));
        printf("%s\n", r.dump().c_str());
        fflush(stdout);
      }
      return 0;
    }

    // ---- validation: teacher-forced logits
    if (!eval_logits.empty()) {
      const auto &ids = prompts[0];
      const int N = (int)ids.size();
      std::vector<float> all((size_t)N * e.vocab);
      int P = split < 0 ? N : std::min(split, N);
      if (vmode == "prefill") P = N;
      std::vector<float> lg;
      if (P > 0) {
        std::vector<int32_t> pre(ids.begin(), ids.begin() + P);
        e.prefill(0, pre, &lg);
        memcpy(all.data(), lg.data(), (size_t)P * e.vocab * 4);
      }
      if (e.tracing = !trace_dir.empty(); e.tracing) e.trace_tag = vmode;
      int pos = P;
      while (pos < N) {
        if (vmode == "decode") {
          e.decode({0}, {ids[(size_t)pos]}, &lg);
          memcpy(all.data() + (size_t)pos * e.vocab, lg.data(), (size_t)e.vocab * 4);
          pos++;
        } else {
          int T = std::min(k + 1, N - pos);
          std::vector<int32_t> tt(ids.begin() + pos, ids.begin() + pos + T);
          e.verify(0, tt, &lg);
          e.commit(0, T, T);
          memcpy(all.data() + (size_t)pos * e.vocab, lg.data(), (size_t)T * e.vocab * 4);
          pos += T;
        }
        e.tracing = false;
      }
      FILE *f = fopen(eval_logits.c_str(), "wb");
      if (!f) throw std::runtime_error("cannot write " + eval_logits);
      fwrite(all.data(), 4, all.size(), f);
      fclose(f);
      printf("wrote logits [%d x %lld] (%s) to %s in %.1fs\n", N, (long long)e.vocab, vmode.c_str(), eval_logits.c_str(),
             now_s() - t1);
      write_traces(e, trace_dir, "eval_" + vmode);
      return 0;
    }

    // ---- generation
    GenStats st;
    std::vector<std::vector<int32_t>> outs;
    auto printer = [&](int32_t t) {
      if (quiet) return;
      if (tok) printf("%s", tok->decode({t}).c_str());
      else printf("%d ", t);
      fflush(stdout);
    };
    if (!trace_dir.empty()) {
      // trace the prefill (unless --trace-skip-prefill) and the first decode steps
      e.tracing = !trace_skip_prefill;
      e.trace_tag = "prefill";
      e.trace_limit = trace_max;
    }
    // tracing is switched off after --trace-tokens generated tokens by the callback
    int ntok = 0;
    auto cb = [&](int32_t t) {
      printer(t);
      ntok++;
      if (!trace_dir.empty()) {
        e.trace_tag = "decode";
        e.tracing = ntok <= trace_tokens;
      }
    };
    if (!quiet && batch == 1) {
      printf("prompt (%zu tokens): ", prompts[0].size());
      if (tok) printf("%s", tok->decode(prompts[0]).c_str());
      printf("\n---\n");
    }
    if (batch > 1 && spec == "mtp") {
      auto *q = dynamic_cast<Qwen35 *>(&e);
      if (!q) throw std::runtime_error("--spec mtp needs a Qwen3.5 model with an MTP head");
      outs = gen_batch_mtp(*q, prompts, n, k, st);
      if (!quiet)
        for (size_t b = 0; b < outs.size(); b++)
          printf("[%zu] %s\n", b, tok ? tok->decode(outs[b]).c_str() : "");
    } else if (batch > 1) {
      if (spec != "none") throw std::runtime_error("--batch > 1 supports --spec mtp or none");
      outs = gen_batch(e, prompts, n, st);
      if (!quiet)
        for (size_t b = 0; b < outs.size(); b++)
          printf("[%zu] %s\n", b, tok ? tok->decode(outs[b]).c_str() : "");
    } else if (spec == "mtp") {
      auto *q = dynamic_cast<Qwen35 *>(&e);
      if (!q) throw std::runtime_error("--spec mtp needs a Qwen3.5 model with an MTP head");
      outs.push_back(gen_spec_mtp(*q, 0, prompts[0], n, k, st, cb));
    } else if (spec == "ngram") {
      outs.push_back(gen_spec_ngram(e, 0, prompts[0], n, k, st, cb, ngram));
    } else {
      outs.push_back(gen_greedy(e, 0, prompts[0], n, st, cb));
    }
    e.tracing = false;
    printf("\n---\n");
    int decode_tokens = st.gen_tokens - (int)outs.size();  // first token comes from prefill
    printf("prompt %d tok, generated %d tok; prefill %.2fs; decode %.2fs (%.2f tok/s %s); "
           "steps %d, tokens/step %.3f, descriptors/step %.0f, npu.exec/step %.2f\n",
           st.prompt_tokens, st.gen_tokens, st.prefill_s, st.decode_s,
           decode_tokens / std::max(1e-9, st.decode_s), npu_host_is_emulated() ? "host emulation" : "wall clock", st.steps,
           (double)decode_tokens / std::max(1, st.steps), (double)st.descs / std::max(1, st.steps),
           (double)st.execs / std::max(1, st.steps));
    if (!npu_host_is_emulated())
      printf("npu (decode): busy %llu cycles, read %llu B, written %llu B, %llu descriptors, %llu TLB misses\n",
             (unsigned long long)st.npu_perf[NPU_PERF_CYCLES_BUSY], (unsigned long long)st.npu_perf[NPU_PERF_BYTES_RD],
             (unsigned long long)st.npu_perf[NPU_PERF_BYTES_WR], (unsigned long long)st.npu_perf[NPU_PERF_DESCS],
             (unsigned long long)st.npu_perf[NPU_PERF_TLB_MISSES]);
    if (!npu_host_is_emulated())
      printf("npu (prefill): busy %llu cycles, read %llu B, written %llu B, %llu descriptors, %llu TLB misses\n",
             (unsigned long long)st.npu_prefill[NPU_PERF_CYCLES_BUSY],
             (unsigned long long)st.npu_prefill[NPU_PERF_BYTES_RD], (unsigned long long)st.npu_prefill[NPU_PERF_BYTES_WR],
             (unsigned long long)st.npu_prefill[NPU_PERF_DESCS], (unsigned long long)st.npu_prefill[NPU_PERF_TLB_MISSES]);
    if (spec != "none") {
      printf("speculation (%s, k=%d): drafted %d accepted %d (%.1f%%), accept histogram:", spec.c_str(), k,
             st.draft_tokens, st.accepted, 100.0 * st.accepted / std::max(1, st.draft_tokens));
      for (int x : st.accept_hist) printf(" %d", x);
      printf("\n");
    }
    res.set("prompt_tokens", Json(st.prompt_tokens));
    res.set("gen_tokens", Json(st.gen_tokens));
    res.set("steps", Json(st.steps));
    res.set("descs", Json(st.descs));
    res.set("execs", Json(st.execs));
    res.set("draft_tokens", Json(st.draft_tokens));
    res.set("accepted", Json(st.accepted));
    Json ah = Json::array();
    for (int x : st.accept_hist) ah.push(Json(x));
    res.set("accept_hist", ah);
    res.set("prefill_s", Json(st.prefill_s));
    res.set("decode_s", Json(st.decode_s));
    {  // the NPU's own counters over decode (zero under host emulation except bytes / MACs / descriptors)
      static const char *names[NPU_PERF_NUM] = {"busy_cycles", "bytes_rd", "bytes_wr", "macs", "fmacs",
                                                "vec_elems", "descs", "tlb_misses"};
      Json pj = Json::object();
      for (int i = 0; i < NPU_PERF_NUM; i++) pj.set(names[i], Json((double)st.npu_perf[i]));
      res.set("npu_decode", pj);
      Json pf = Json::object();
      for (int i = 0; i < NPU_PERF_NUM; i++) pf.set(names[i], Json((double)st.npu_prefill[i]));
      res.set("npu_prefill", pf);
    }
    Json oj = Json::array();
    for (auto &o : outs) {
      Json a = Json::array();
      for (int32_t t : o) a.push(Json(t));
      oj.push(a);
    }
    res.set("outputs", oj);
    Json pj = Json::array();
    for (auto &pr : prompts) {
      Json a = Json::array();
      for (int32_t t : pr) a.push(Json(t));
      pj.push(a);
    }
    res.set("prompt_ids", pj);
    if (tok) {
      Json ot = Json::array();
      for (auto &o : outs) ot.push(Json(tok->decode(o)));
      res.set("texts", ot);
    }
    write_traces(e, trace_dir, spec);
    if (!json_out.empty()) write_file(json_out, res.dump(1));
    hwprof_dump();  // before the engine is torn down
  } catch (std::exception &ex) {
    fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
  return 0;
}
