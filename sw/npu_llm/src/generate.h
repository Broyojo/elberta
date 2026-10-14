// Generation drivers on top of the engine: greedy decoding, speculative
// decoding (MTP head or prompt-lookup n-gram drafts) and batched decoding.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "engine.h"

namespace nl {

struct GenStats {
  int prompt_tokens = 0, gen_tokens = 0;
  int steps = 0;            // main-model decode / verify steps
  int draft_tokens = 0;     // drafted tokens offered to the verifier
  int accepted = 0;         // drafts accepted
  std::vector<int> accept_hist;  // steps with n accepted drafts
  double prefill_s = 0, decode_s = 0;
  uint64_t descs = 0;       // descriptors executed in decode (all graphs)
  uint64_t execs = 0;       // npu.exec calls in decode
};

using TokenCb = std::function<void(int32_t)>;

std::vector<int32_t> gen_greedy(Engine &e, int seq, const std::vector<int32_t> &prompt, int n, GenStats &st,
                                const TokenCb &cb = nullptr);
std::vector<int32_t> gen_spec_mtp(Qwen35 &e, int seq, const std::vector<int32_t> &prompt, int n, int k,
                                  GenStats &st, const TokenCb &cb = nullptr);
std::vector<int32_t> gen_spec_ngram(Engine &e, int seq, const std::vector<int32_t> &prompt, int n, int k,
                                    GenStats &st, const TokenCb &cb = nullptr, int max_ngram = 3);
std::vector<std::vector<int32_t>> gen_batch(Engine &e, const std::vector<std::vector<int32_t>> &prompts, int n,
                                            GenStats &st);

bool is_eos(const Engine &e, int32_t t);

}  // namespace nl
