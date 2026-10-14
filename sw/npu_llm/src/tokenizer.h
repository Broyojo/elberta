// Byte-level BPE tokenizer driven by a Hugging Face tokenizer.json (Qwen3.5 /
// GPT-style pre-tokenizer regex implemented by hand; Unicode classes are
// approximated by code-point ranges, exact for ASCII / Latin text).
// SentencePiece-style BPE vocabularies (Gemma: "▁" word prefix, byte
// fallback <0xNN>) are supported for decode and a greedy-merge encode.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.h"

namespace nl {

class Tokenizer {
 public:
  Tokenizer(const std::string &tokenizer_json, const Json &model_cfg);
  std::vector<int32_t> encode(const std::string &text) const;
  std::string decode(const std::vector<int32_t> &ids) const;
  std::string chat(const std::string &user) const;  // single-turn chat prompt (non-thinking)
  int vocab_size() const { return (int)id2tok_.size(); }

 private:
  bool bytelevel_ = true;
  std::string arch_;
  std::unordered_map<std::string, int32_t> tok2id_;
  std::vector<std::string> id2tok_;
  std::unordered_map<std::string, int32_t> merge_rank_;
  std::vector<std::pair<std::string, int32_t>> added_;  // sorted by length desc
  std::vector<bool> is_added_;
  uint32_t byte2cp_[256];
  std::unordered_map<uint32_t, uint8_t> cp2byte_;
  mutable std::unordered_map<std::string, std::vector<int32_t>> cache_;
  void bpe(const std::string &word, std::vector<int32_t> &out) const;
  std::vector<std::string> pretokenize(const std::string &s) const;
};

}  // namespace nl
