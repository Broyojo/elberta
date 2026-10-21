// npu-llm-convert: Hugging Face checkpoint (config.json + *.safetensors) ->
// .npullm (weights pre-laid-out for the NPU: fused projections, block-32
// Q4/Q8 with fp16 scales, transposed conv kernels, f32 norms).
//
//   npu-llm-convert <hf_dir> <out.npullm> [--wtype q4|q8|bf16|f32] [--lm-head q4|q8|bf16|f32]
//                   [--embed bf16|f32] [--q4-search] [--q4-gptq <q.safetensors>] [--no-mtp]
//
// --q4-gptq takes precomputed block-32 Q4 weights (tools/export_gptq.py:
// "<hf linear name>.q" int8 [N,K] in [-8,7] and ".d" fp16 [N,K/32]) and packs
// them as-is, so the deployed model carries exactly the GPTQ weights the
// quality evaluation measures; linears missing from the file fall back to RTN.
#include <cmath>
#include <memory>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "fileio.h"
#include "json.h"

using namespace nl;

namespace {

struct Opts {
  std::string wtype = "q4", lm_head, embed, gemma_ple = "bf16";
  int q4_mode = 0;  // 0 rtn, 1 search, 2 qat
  std::string gptq;  // precomputed Q4 (q, d) safetensors
  bool mtp = true;
};

std::vector<uint8_t> f32_bytes(const std::vector<float> &v) {
  std::vector<uint8_t> b(v.size() * 4);
  memcpy(b.data(), v.data(), b.size());
  return b;
}

struct Conv {
  const SafeTensors &st;
  NlWriter &w;
  Opts o;
  size_t params = 0;
  const SafeTensors *gq = nullptr;
  int gq_hit = 0, gq_miss = 0;

  static std::string gq_key(std::string s) {
    if (s.size() > 7 && s.compare(s.size() - 7, 7, ".weight") == 0) s.resize(s.size() - 7);
    const std::string lm = "model.language_model.";
    if (s.rfind(lm, 0) == 0) s = "model." + s.substr(lm.size());
    return s;
  }

  // pack precomputed GPTQ blocks of `srcs` (row-concatenated); false if absent
  bool put_gptq(const std::string &name, const std::vector<std::string> &srcs) {
    if (!gq) return false;
    for (auto &s : srcs)
      if (!gq->has(gq_key(s) + ".q")) { gq_miss++; return false; }
    int64_t N = 0, K = -1;
    std::vector<uint8_t> q, sc;
    for (auto &s : srcs) {
      const StTensor &tq = gq->get(gq_key(s) + ".q"), &td = gq->get(gq_key(s) + ".d");
      if (tq.dtype != "I8" || td.dtype != "F16") throw std::runtime_error(s + ": gptq dtypes");
      int64_t n = tq.shape[0], k = tq.shape[1];
      if (K >= 0 && k != K) throw std::runtime_error(s + ": gptq K mismatch");
      if (k % 32 || td.shape[0] != n || td.shape[1] != k / 32) throw std::runtime_error(s + ": gptq shape");
      K = k;
      N += n;
      const int8_t *qp = (const int8_t *)tq.data;
      for (int64_t i = 0; i < n * k; i += 2) {
        int a = qp[i], b = qp[i + 1];
        if (a < -8 || a > 7 || b < -8 || b > 7) throw std::runtime_error(s + ": gptq q out of range");
        q.push_back((uint8_t)((a & 15) | ((b & 15) << 4)));
      }
      sc.insert(sc.end(), td.data, td.data + td.nbytes);
    }
    params += (size_t)(N * K);
    w.add(name, "q4", {N, K}, std::move(q), std::move(sc));
    gq_hit++;
    return true;
  }

  std::vector<float> f32(const std::string &n) { return st.get(n).to_f32(); }

  void put_f32(const std::string &name, const std::vector<float> &v, std::vector<int64_t> shape = {}) {
    if (shape.empty()) shape = {(int64_t)v.size()};
    w.add(name, "f32", shape, f32_bytes(v));
  }

  // rows-concatenated linear weight [N, K] in the requested format
  void put_linear(const std::string &name, const std::vector<float> &W, int64_t N, int64_t K, const std::string &fmt) {
    params += (size_t)(N * K);
    if (fmt == "f32") {
      w.add(name, "f32", {N, K}, f32_bytes(W));
    } else if (fmt == "bf16") {
      std::vector<uint8_t> b((size_t)(N * K * 2));
      auto *p = (uint16_t *)b.data();
      for (int64_t i = 0; i < N * K; i++) p[i] = f32_to_bf16(W[(size_t)i]);
      w.add(name, "bf16", {N, K}, std::move(b));
    } else if (fmt == "q4") {
      std::vector<uint8_t> q((size_t)(N * K / 2)), s((size_t)(N * K / 32 * 2));
      quant_q4(W.data(), N, K, q.data(), (uint16_t *)s.data(), o.q4_mode);
      w.add(name, "q4", {N, K}, std::move(q), std::move(s));
    } else if (fmt == "q8") {
      std::vector<uint8_t> q((size_t)(N * K)), s((size_t)(N * K / 32 * 2));
      quant_q8(W.data(), N, K, (int8_t *)q.data(), (uint16_t *)s.data());
      w.add(name, "q8", {N, K}, std::move(q), std::move(s));
    } else throw std::runtime_error("bad weight format " + fmt);
  }

  // concatenation of several HF linear weights along N
  void put_cat(const std::string &name, const std::vector<std::string> &srcs, const std::string &fmt) {
    if (fmt == "q4" && put_gptq(name, srcs)) return;
    std::vector<float> W;
    int64_t N = 0, K = -1;
    for (auto &s : srcs) {
      const StTensor &t = st.get(s);
      if (t.shape.size() != 2) throw std::runtime_error(s + ": not 2-D");
      if (K >= 0 && t.shape[1] != K) throw std::runtime_error(s + ": K mismatch");
      K = t.shape[1];
      N += t.shape[0];
      auto v = t.to_f32();
      W.insert(W.end(), v.begin(), v.end());
    }
    put_linear(name, W, N, K, fmt);
  }

  void put_embed(const std::string &name, const std::string &src, const std::string &fmt) {
    const StTensor &t = st.get(src);
    int64_t V = t.shape[0], H = t.shape[1];
    if (fmt == "bf16" && t.dtype == "BF16") {
      std::vector<uint8_t> b(t.data, t.data + t.nbytes);
      w.add(name, "bf16", {V, H}, std::move(b));
    } else if (fmt == "bf16") {
      auto v = t.to_f32();
      std::vector<uint8_t> b((size_t)(V * H * 2));
      auto *p = (uint16_t *)b.data();
      for (int64_t i = 0; i < V * H; i++) p[i] = f32_to_bf16(v[(size_t)i]);
      w.add(name, "bf16", {V, H}, std::move(b));
    } else if (fmt == "f32") {
      w.add(name, "f32", {V, H}, f32_bytes(t.to_f32()));
    } else throw std::runtime_error("bad embed format " + fmt);
  }
};

void convert_qwen35(const std::string &dir, const Json &hf, NlWriter &w, Opts &o) {
  const Json &tc = hf.has("text_config") ? hf["text_config"] : hf;
  SafeTensors st(dir);
  Conv c{st, w, o};
  std::unique_ptr<SafeTensors> gq;
  if (!o.gptq.empty()) { gq.reset(new SafeTensors(o.gptq)); c.gq = gq.get(); }
  std::string pre = st.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
  const int64_t H = tc["hidden_size"].i64(), L = tc["num_hidden_layers"].i64(), V = tc["vocab_size"].i64();
  const int64_t Hq = tc["num_attention_heads"].i64(), Hkv = tc["num_key_value_heads"].i64();
  const int64_t D = tc.geti("head_dim", H / Hq);
  const int64_t Hk = tc["linear_num_key_heads"].i64(), Hv = tc["linear_num_value_heads"].i64();
  const int64_t Dk = tc["linear_key_head_dim"].i64(), Dv = tc["linear_value_head_dim"].i64();
  const int64_t convk = tc.geti("linear_conv_kernel_dim", 4);
  if (convk != 4) throw std::runtime_error("only conv kernel 4 supported");
  const Json &rp = tc.has("rope_parameters") ? tc["rope_parameters"] : tc;
  const double theta = rp.getf("rope_theta", tc.getf("rope_theta", 1e7));
  const double prf = rp.getf("partial_rotary_factor", tc.getf("partial_rotary_factor", 1.0));
  const bool tie = hf.getb("tie_word_embeddings", tc.getb("tie_word_embeddings", false));

  Json &cfg = w.config();
  cfg.set("arch", "qwen3_5");
  cfg.set("hidden", Json(H)); cfg.set("layers", Json(L)); cfg.set("vocab", Json(V));
  cfg.set("inter", Json(tc["intermediate_size"].i64()));
  cfg.set("n_heads", Json(Hq)); cfg.set("n_kv", Json(Hkv)); cfg.set("head_dim", Json(D));
  cfg.set("rope_theta", Json(theta)); cfg.set("rot_dim", Json((int64_t)(D * prf)));
  cfg.set("rms_eps", Json(tc.getf("rms_norm_eps", 1e-6)));
  cfg.set("lin_k_heads", Json(Hk)); cfg.set("lin_v_heads", Json(Hv));
  cfg.set("lin_dk", Json(Dk)); cfg.set("lin_dv", Json(Dv)); cfg.set("conv_k", Json(convk));
  cfg.set("tie", Json(tie));
  Json eos = Json::array();
  if (tc["eos_token_id"].t == Json::ARR) for (auto &e : tc["eos_token_id"].a) eos.push(e);
  else eos.push(Json(tc.geti("eos_token_id", 248044)));
  eos.push(Json((int64_t)248046));  // <|im_end|>
  cfg.set("eos", eos);
  Json lt = Json::array();
  for (auto &x : tc["layer_types"].a) lt.push(Json(x.str() == "full_attention" ? "full" : "linear"));
  cfg.set("layer_types", lt);
  const bool has_mtp = o.mtp && st.has("mtp.fc.weight");
  cfg.set("mtp", Json(has_mtp));
  cfg.set("wtype", o.wtype); cfg.set("lm_head_type", o.lm_head); cfg.set("embed_type", o.embed);

  printf("qwen3.5: H=%lld L=%lld V=%lld heads=%lld/%lld D=%lld lin=%lld/%lld x %lld/%lld tie=%d mtp=%d\n",
         (long long)H, (long long)L, (long long)V, (long long)Hq, (long long)Hkv, (long long)D, (long long)Hk,
         (long long)Hv, (long long)Dk, (long long)Dv, tie, has_mtp);

  c.put_embed("embed", pre + "embed_tokens.weight", o.embed);
  std::string head_src = tie ? pre + "embed_tokens.weight" : "lm_head.weight";
  if (tie && o.lm_head == o.embed) w.alias("lm_head", "embed");
  else {
    const StTensor &t = st.get(head_src);
    if (o.lm_head == "q4" && c.gq && c.gq->has("lm_head.q")) c.put_gptq("lm_head", {"lm_head"});
    else c.put_linear("lm_head", t.to_f32(), t.shape[0], t.shape[1], o.lm_head);
  }
  c.put_f32("final_norm", c.f32(pre + "norm.weight"));

  auto attn_layer = [&](const std::string &src, const std::string &dst) {
    c.put_cat(dst + ".qkv", {src + "self_attn.q_proj.weight", src + "self_attn.k_proj.weight", src + "self_attn.v_proj.weight"},
              o.wtype);
    c.put_f32(dst + ".q_norm", c.f32(src + "self_attn.q_norm.weight"));
    c.put_f32(dst + ".k_norm", c.f32(src + "self_attn.k_norm.weight"));
    c.put_cat(dst + ".o_proj", {src + "self_attn.o_proj.weight"}, o.wtype);
  };
  auto mlp = [&](const std::string &src, const std::string &dst) {
    c.put_f32(dst + ".in_norm", c.f32(src + "input_layernorm.weight"));
    c.put_f32(dst + ".post_norm", c.f32(src + "post_attention_layernorm.weight"));
    c.put_cat(dst + ".gate_up", {src + "mlp.gate_proj.weight", src + "mlp.up_proj.weight"}, o.wtype);
    c.put_cat(dst + ".down", {src + "mlp.down_proj.weight"}, o.wtype);
  };
  for (int64_t i = 0; i < L; i++) {
    std::string src = pre + "layers." + std::to_string(i) + ".", dst = "l" + std::to_string(i);
    mlp(src, dst);
    if (tc["layer_types"][i].str() == "full_attention") {
      attn_layer(src, dst);
    } else {
      std::string la = src + "linear_attn.";
      c.put_cat(dst + ".in_proj", {la + "in_proj_qkv.weight", la + "in_proj_z.weight", la + "in_proj_a.weight",
                                   la + "in_proj_b.weight"}, o.wtype);
      const StTensor &cw = st.get(la + "conv1d.weight");  // [C, 1, 4]
      int64_t C = cw.shape[0];
      std::vector<float> ct((size_t)(4 * C));
      for (int64_t ch = 0; ch < C; ch++)
        for (int j = 0; j < 4; j++) ct[(size_t)(j * C + ch)] = cw.at(ch * 4 + j);
      c.put_f32(dst + ".conv_w", ct, {4, C});
      auto dtb = c.f32(la + "dt_bias"), alog = c.f32(la + "A_log");
      std::vector<float> g;
      g.insert(g.end(), dtb.begin(), dtb.end());
      for (float a : alog) g.push_back(-std::exp(a));
      c.put_f32(dst + ".gate_c", g);
      c.put_f32(dst + ".gnorm", c.f32(la + "norm.weight"));
      c.put_cat(dst + ".out_proj", {la + "out_proj.weight"}, o.wtype);
    }
    printf("  layer %lld done\r", (long long)i);
    fflush(stdout);
  }
  if (has_mtp) {
    c.put_f32("mtp.e_norm", c.f32("mtp.pre_fc_norm_embedding.weight"));
    c.put_f32("mtp.h_norm", c.f32("mtp.pre_fc_norm_hidden.weight"));
    c.put_cat("mtp.fc", {"mtp.fc.weight"}, o.wtype);
    mlp("mtp.layers.0.", "mtp.l0");
    attn_layer("mtp.layers.0.", "mtp.l0");
    c.put_f32("mtp.norm", c.f32("mtp.norm.weight"));
  }
  printf("\nlinear params: %.1f M\n", c.params / 1e6);
  if (c.gq) {
    printf("gptq: %d tensors packed from %s, %d fell back to rtn\n", c.gq_hit, o.gptq.c_str(), c.gq_miss);
    w.config().set("q4_gptq", Json((int64_t)c.gq_hit));
  }
}

}  // namespace

void convert_gemma4(const std::string &dir, const Json &hf, NlWriter &w, const std::string &wtype,
                    const std::string &lm_head, const std::string &embed, int q4_mode);

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr,
            "usage: %s <hf_dir> <out.npullm> [--wtype q4|q8|bf16|f32] [--lm-head q4|q8|bf16|f32] [--embed bf16|f32] "
            "[--q4-search|--q4-qat] [--q4-gptq q.safetensors] [--no-mtp]\n",
            argv[0]);
    return 1;
  }
  std::string dir = argv[1], out = argv[2];
  Opts o;
  for (int i = 3; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--wtype") o.wtype = next();
    else if (a == "--lm-head") o.lm_head = next();
    else if (a == "--embed") o.embed = next();
    else if (a == "--q4-search") o.q4_mode = 1;
    else if (a == "--q4-qat") o.q4_mode = 2;
    else if (a == "--q4-gptq") o.gptq = next();
    else if (a == "--no-mtp") o.mtp = false;
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  if (o.embed.empty()) o.embed = o.wtype == "f32" ? "f32" : "bf16";
  if (o.lm_head.empty()) o.lm_head = (o.wtype == "q4" || o.wtype == "q8") ? "q8" : o.wtype;
  try {
    Json hf = Json::load(dir + "/config.json");
    NlWriter w(out);
    std::string mt = hf.gets("model_type", "");
    std::string tmt = hf["text_config"].gets("model_type", "");
    if (mt.rfind("qwen3_5", 0) == 0 || tmt.rfind("qwen3_5", 0) == 0) convert_qwen35(dir, hf, w, o);
    else if (mt.rfind("gemma4", 0) == 0 || tmt.rfind("gemma4", 0) == 0)
      convert_gemma4(dir, hf, w, o.wtype, o.lm_head, o.embed, o.q4_mode);
    else throw std::runtime_error("unsupported model_type " + mt);
    w.config().set("q4_mode", Json(o.q4_mode == 0 ? "rtn" : o.q4_mode == 1 ? "search" : "qat"));
    // tokenizer (raw HF tokenizer.json) for the built-in BPE tokenizer
    try {
      std::string tj = read_file(dir + "/tokenizer.json");
      w.add("tokenizer.json", "u8", {(int64_t)tj.size()}, std::vector<uint8_t>(tj.begin(), tj.end()));
    } catch (std::exception &) {
      fprintf(stderr, "warning: no tokenizer.json\n");
    }
    w.finish();
    printf("wrote %s (%.1f MB)\n", out.c_str(), w.bytes() / 1e6);
  } catch (std::exception &e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
