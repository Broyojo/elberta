// Gemma 4 (E-models with per-layer embeddings + KV sharing, and the dense
// "unified" 12B with k_eq_v global layers): HF safetensors -> .npullm.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "fileio.h"
#include "json.h"

using namespace nl;

namespace {
std::vector<uint8_t> f32b(const std::vector<float> &v) {
  std::vector<uint8_t> b(v.size() * 4);
  memcpy(b.data(), v.data(), b.size());
  return b;
}
}  // namespace

void convert_gemma4(const std::string &dir, const Json &hf, NlWriter &w, const std::string &wtype,
                    const std::string &lm_head, const std::string &embed, int q4_mode) {
  const Json &tc = hf.has("text_config") ? hf["text_config"] : hf;
  SafeTensors st(dir);
  std::string pre = st.has("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
  const int64_t H = tc["hidden_size"].i64(), L = tc["num_hidden_layers"].i64(), V = tc["vocab_size"].i64();
  const int64_t Hq = tc["num_attention_heads"].i64(), Hkv = tc["num_key_value_heads"].i64();
  const int64_t D = tc.geti("head_dim", 256), GD = tc.geti("global_head_dim", D);
  const int64_t nshared = tc.geti("num_kv_shared_layers", 0), ple = tc.geti("hidden_size_per_layer_input", 0);
  const bool keqv = tc.getb("attention_k_eq_v", false);
  const Json &rp = tc["rope_parameters"];
  std::vector<std::string> types;
  for (auto &t : tc["layer_types"].a) types.push_back(t.str() == "full_attention" ? "full" : "sliding");

  auto f32v = [&](const std::string &n) { return st.get(n).to_f32(); };
  size_t params = 0;
  auto put_linear = [&](const std::string &name, const std::vector<float> &W, int64_t N, int64_t K,
                        const std::string &fmt) {
    params += (size_t)(N * K);
    if (fmt == "f32") w.add(name, "f32", {N, K}, f32b(W));
    else if (fmt == "bf16") {
      std::vector<uint8_t> b((size_t)(N * K * 2));
      auto *p = (uint16_t *)b.data();
      for (int64_t i = 0; i < N * K; i++) p[i] = f32_to_bf16(W[(size_t)i]);
      w.add(name, "bf16", {N, K}, std::move(b));
    } else if (fmt == "q4") {
      std::vector<uint8_t> q((size_t)(N * K / 2)), s((size_t)(N * K / 32 * 2));
      quant_q4(W.data(), N, K, q.data(), (uint16_t *)s.data(), q4_mode);
      w.add(name, "q4", {N, K}, std::move(q), std::move(s));
    } else if (fmt == "q8") {
      std::vector<uint8_t> q((size_t)(N * K)), s((size_t)(N * K / 32 * 2));
      quant_q8(W.data(), N, K, (int8_t *)q.data(), (uint16_t *)s.data());
      w.add(name, "q8", {N, K}, std::move(q), std::move(s));
    } else throw std::runtime_error("bad format " + fmt);
  };
  auto put_cat = [&](const std::string &name, const std::vector<std::string> &srcs, const std::string &fmt) {
    std::vector<float> W;
    int64_t N = 0, K = -1;
    for (auto &s : srcs) {
      const StTensor &t = st.get(s);
      K = t.shape[1];
      N += t.shape[0];
      auto v = t.to_f32();
      W.insert(W.end(), v.begin(), v.end());
    }
    put_linear(name, W, N, K, fmt);
    return N;
  };
  auto put_f32 = [&](const std::string &name, const std::vector<float> &v) { w.add(name, "f32", {(int64_t)v.size()}, f32b(v)); };
  auto put_bf16_raw = [&](const std::string &name, const std::string &src) {
    const StTensor &t = st.get(src);
    if (t.dtype != "BF16") throw std::runtime_error(src + ": expected bf16");
    w.add(name, "bf16", t.shape, std::vector<uint8_t>(t.data, t.data + t.nbytes));
  };

  Json &cfg = w.config();
  cfg.set("arch", "gemma4");
  cfg.set("hidden", Json(H)); cfg.set("layers", Json(L)); cfg.set("vocab", Json(V));
  cfg.set("n_heads", Json(Hq)); cfg.set("n_kv", Json(Hkv)); cfg.set("head_dim", Json(D)); cfg.set("g_head_dim", Json(GD));
  cfg.set("window", Json(tc.geti("sliding_window", 512)));
  cfg.set("theta_s", Json(rp["sliding_attention"].getf("rope_theta", 1e4)));
  cfg.set("theta_f", Json(rp["full_attention"].getf("rope_theta", 1e6)));
  cfg.set("prf_f", Json(rp["full_attention"].getf("partial_rotary_factor", 1.0)));
  cfg.set("rope_f_type", rp["full_attention"].gets("rope_type", "default"));
  cfg.set("k_eq_v", Json(keqv));
  cfg.set("kv_shared", Json(nshared));
  cfg.set("ple_dim", Json(ple));
  cfg.set("softcap", Json(tc.getf("final_logit_softcapping", 0.0)));
  cfg.set("rms_eps", Json(tc.getf("rms_norm_eps", 1e-6)));
  cfg.set("embed_scale", Json((double)(float)std::sqrt((double)H)));
  Json lt = Json::array();
  for (auto &t : types) lt.push(Json(t));
  cfg.set("layer_types", lt);
  Json eos = Json::array();
  eos.push(Json(1)); eos.push(Json(106));
  cfg.set("eos", eos);
  cfg.set("tie", Json(true));
  cfg.set("mtp", Json(false));
  cfg.set("wtype", wtype); cfg.set("lm_head_type", lm_head); cfg.set("embed_type", embed);
  printf("gemma4: H=%lld L=%lld V=%lld heads=%lld kv=%lld D=%lld/%lld kv_shared=%lld ple=%lld k_eq_v=%d\n",
         (long long)H, (long long)L, (long long)V, (long long)Hq, (long long)Hkv, (long long)D, (long long)GD,
         (long long)nshared, (long long)ple, keqv);

  // embeddings / head
  // --embed head: no embedding table; the engine gathers the token's rows of the (tied) Q8 LM head and dequantises
  // them (saves the 2 GB bf16 table of a 12B model)
  if (embed == "head" && lm_head != "q8") throw std::runtime_error("--embed head needs --lm-head q8");
  if (embed == "bf16") put_bf16_raw("embed", pre + "embed_tokens.weight");
  else if (embed != "head") w.add("embed", "f32", {V, H}, f32b(f32v(pre + "embed_tokens.weight")));
  if (lm_head == embed) w.alias("lm_head", "embed");
  else {
    const StTensor &t = st.get(pre + "embed_tokens.weight");
    put_linear("lm_head", t.to_f32(), V, H, lm_head);
  }
  put_f32("final_norm", f32v(pre + "norm.weight"));
  if (ple) {
    put_bf16_raw("ple_embed", pre + "embed_tokens_per_layer.weight");
    put_cat("ple_model_proj", {pre + "per_layer_model_projection.weight"}, wtype);
    put_f32("ple_proj_norm", f32v(pre + "per_layer_projection_norm.weight"));
  }
  Json scal = Json::array(), gkv = Json::array(), inter = Json::array();
  for (int64_t i = 0; i < L; i++) {
    std::string s = pre + "layers." + std::to_string(i) + ".", d = "l" + std::to_string(i);
    const bool shared = nshared > 0 && i >= L - nshared;
    const int64_t hd = types[(size_t)i] == "full" ? GD : D;
    put_f32(d + ".in_norm", f32v(s + "input_layernorm.weight"));
    put_f32(d + ".post_attn_norm", f32v(s + "post_attention_layernorm.weight"));
    put_f32(d + ".pre_ffw_norm", f32v(s + "pre_feedforward_layernorm.weight"));
    put_f32(d + ".post_ffw_norm", f32v(s + "post_feedforward_layernorm.weight"));
    put_f32(d + ".q_norm", f32v(s + "self_attn.q_norm.weight"));
    if (!shared) {
      std::vector<std::string> srcs{s + "self_attn.q_proj.weight", s + "self_attn.k_proj.weight"};
      if (st.has(s + "self_attn.v_proj.weight") && !(keqv && types[(size_t)i] == "full")) srcs.push_back(s + "self_attn.v_proj.weight");
      put_cat(d + ".qkv", srcs, wtype);
      put_f32(d + ".k_norm", f32v(s + "self_attn.k_norm.weight"));
      gkv.push(Json(st.get(s + "self_attn.k_proj.weight").shape[0] / hd));
    } else {
      put_cat(d + ".q", {s + "self_attn.q_proj.weight"}, wtype);
      gkv.push(Json(0));
    }
    put_cat(d + ".o_proj", {s + "self_attn.o_proj.weight"}, wtype);
    int64_t I = put_cat(d + ".gate_up", {s + "mlp.gate_proj.weight", s + "mlp.up_proj.weight"}, wtype) / 2;
    inter.push(Json(I));
    put_cat(d + ".down", {s + "mlp.down_proj.weight"}, wtype);
    if (ple) {
      put_cat(d + ".ple_gate", {s + "per_layer_input_gate.weight"}, wtype);
      put_cat(d + ".ple_proj", {s + "per_layer_projection.weight"}, wtype);
      put_f32(d + ".ple_norm", f32v(s + "post_per_layer_input_norm.weight"));
    }
    scal.push(Json((double)(st.has(s + "layer_scalar") ? st.get(s + "layer_scalar").at(0) : 1.0f)));
    printf("  layer %lld done\r", (long long)i);
    fflush(stdout);
  }
  cfg.set("layer_scalar", scal);
  cfg.set("layer_kv_heads", gkv);
  cfg.set("layer_inter", inter);
  printf("\nlinear params: %.1f M\n", params / 1e6);
}
