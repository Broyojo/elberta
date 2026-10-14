#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace nl {

namespace {
void put_utf8(std::string &s, uint32_t c) {
  if (c < 0x80) s += (char)c;
  else if (c < 0x800) { s += (char)(0xc0 | (c >> 6)); s += (char)(0x80 | (c & 0x3f)); }
  else if (c < 0x10000) { s += (char)(0xe0 | (c >> 12)); s += (char)(0x80 | ((c >> 6) & 0x3f)); s += (char)(0x80 | (c & 0x3f)); }
  else { s += (char)(0xf0 | (c >> 18)); s += (char)(0x80 | ((c >> 12) & 0x3f)); s += (char)(0x80 | ((c >> 6) & 0x3f)); s += (char)(0x80 | (c & 0x3f)); }
}

// decode one UTF-8 code point at s[i]; returns length (invalid bytes -> 1, cp = byte)
int get_utf8(const std::string &s, size_t i, uint32_t &cp) {
  unsigned char c = (unsigned char)s[i];
  int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
  if (n == 1 || i + n > s.size()) { cp = c; return 1; }
  cp = c & (0xff >> (n + 1));
  for (int k = 1; k < n; k++) {
    unsigned char d = (unsigned char)s[i + k];
    if ((d & 0xc0) != 0x80) { cp = c; return 1; }
    cp = (cp << 6) | (d & 0x3f);
  }
  return n;
}

bool is_space(uint32_t c) {
  return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
         c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
bool is_mark(uint32_t c) {
  return (c >= 0x300 && c <= 0x36f) || (c >= 0x483 && c <= 0x489) || (c >= 0x591 && c <= 0x5c7 && c != 0x5be && c != 0x5c0 && c != 0x5c3 && c != 0x5c6) ||
         (c >= 0x610 && c <= 0x61a) || (c >= 0x64b && c <= 0x65f) || c == 0x670 || (c >= 0x6d6 && c <= 0x6ed && c != 0x6dd && c != 0x6de && c != 0x6e5 && c != 0x6e6) ||
         (c >= 0x900 && c <= 0x903) || (c >= 0x93a && c <= 0x94f && c != 0x93d) || (c >= 0x951 && c <= 0x957) ||
         (c >= 0x962 && c <= 0x963) || c == 0xe31 || (c >= 0xe34 && c <= 0xe3a) || (c >= 0xe47 && c <= 0xe4e) ||
         (c >= 0x1ab0 && c <= 0x1aff) || (c >= 0x1dc0 && c <= 0x1dff) || (c >= 0x20d0 && c <= 0x20ff) ||
         (c >= 0xfe00 && c <= 0xfe0f) || (c >= 0xfe20 && c <= 0xfe2f) || (c >= 0x3099 && c <= 0x309a);
}
bool is_number(uint32_t c) {
  return (c >= '0' && c <= '9') || c == 0xb2 || c == 0xb3 || c == 0xb9 || (c >= 0xbc && c <= 0xbe) ||
         (c >= 0x660 && c <= 0x669) || (c >= 0x6f0 && c <= 0x6f9) || (c >= 0x966 && c <= 0x96f) ||
         c == 0x2070 || (c >= 0x2074 && c <= 0x2079) || (c >= 0x2080 && c <= 0x2089) || (c >= 0x2150 && c <= 0x2189) ||
         (c >= 0x2460 && c <= 0x249b) || (c >= 0x3007 && c <= 0x3007) || (c >= 0x3021 && c <= 0x3029) ||
         (c >= 0xff10 && c <= 0xff19);
}
bool is_letter(uint32_t c) {
  if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  if (c < 0xc0) return c == 0xaa || c == 0xb5 || c == 0xba;
  if (c == 0xd7 || c == 0xf7) return false;
  if (is_space(c) || is_mark(c) || is_number(c)) return false;
  if (c >= 0x2000 && c <= 0x2bff) return (c >= 0x2100 && c <= 0x214f && c != 0x2100 && c != 0x2101);  // letterlike
  if (c >= 0x2e00 && c <= 0x2e7f) return false;
  if (c >= 0x3000 && c <= 0x303f) return c == 0x3005 || c == 0x3006 || (c >= 0x3031 && c <= 0x3035) || c == 0x303b || c == 0x303c;
  if (c >= 0xff00 && c <= 0xff65) return (c >= 0xff21 && c <= 0xff3a) || (c >= 0xff41 && c <= 0xff5a);
  if (c >= 0xfe10 && c <= 0xfe6f) return false;
  if (c >= 0xe000 && c <= 0xf8ff) return false;
  if (c >= 0x1f000 && c <= 0x1faff) return false;
  if (c >= 0x2190 && c <= 0x23ff) return false;
  // punctuation inside common scripts
  if (c == 0x37e || c == 0x387 || c == 0x55a || c == 0x589 || c == 0x5be || c == 0x60c || c == 0x61b || c == 0x61f ||
      c == 0x6d4 || c == 0x964 || c == 0x965 || c == 0xe3f)
    return false;
  return true;
}

enum Cls { C_L, C_M, C_N, C_S, C_O };
Cls cls(uint32_t c) {
  if (is_space(c)) return C_S;
  if (is_number(c)) return C_N;
  if (is_mark(c)) return C_M;
  if (is_letter(c)) return C_L;
  return C_O;
}
}  // namespace

Tokenizer::Tokenizer(const std::string &tj, const Json &cfg) {
  arch_ = cfg.gets("arch", "");
  Json j = Json::parse(tj);
  const Json &m = j["model"];
  const Json &voc = m["vocab"];
  int32_t maxid = 0;
  if (voc.t == Json::OBJ) {
    for (auto &kv : voc.o) {
      int32_t id = (int32_t)kv.second.i64();
      tok2id_[kv.first] = id;
      maxid = std::max(maxid, id);
    }
  } else if (voc.t == Json::ARR) {  // [[piece, score], ...] (unigram) - decode only
    for (size_t i = 0; i < voc.a.size(); i++) {
      tok2id_[voc.a[i][0].str()] = (int32_t)i;
      maxid = (int32_t)i;
    }
  }
  for (auto &a : j["added_tokens"].a) maxid = std::max(maxid, (int32_t)a["id"].i64());
  id2tok_.assign((size_t)maxid + 1, "");
  is_added_.assign((size_t)maxid + 1, false);
  for (auto &kv : tok2id_) id2tok_[(size_t)kv.second] = kv.first;
  for (auto &a : j["added_tokens"].a) {
    int32_t id = (int32_t)a["id"].i64();
    id2tok_[(size_t)id] = a["content"].str();
    is_added_[(size_t)id] = true;
    added_.emplace_back(a["content"].str(), id);
  }
  std::sort(added_.begin(), added_.end(), [](auto &x, auto &y) { return x.first.size() > y.first.size(); });
  int32_t r = 0;
  for (auto &mg : m["merges"].a) {
    std::string key = mg.t == Json::STR ? mg.s : mg[0].str() + " " + mg[1].str();
    merge_rank_.emplace(key, r++);
  }
  // pre-tokenizer type: byte-level (GPT/Qwen) or metaspace (SentencePiece/Gemma)
  std::string pt = j["pre_tokenizer"].dump();
  bytelevel_ = pt.find("ByteLevel") != std::string::npos || j["decoder"].dump().find("ByteLevel") != std::string::npos;
  // GPT-2 bytes_to_unicode
  int n = 0;
  for (int b = 0; b < 256; b++) {
    bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    byte2cp_[b] = keep ? (uint32_t)b : (uint32_t)(256 + n++);
    cp2byte_[byte2cp_[b]] = (uint8_t)b;
  }
}

std::vector<std::string> Tokenizer::pretokenize(const std::string &s) const {
  // code points + classes
  std::vector<uint32_t> cp;
  std::vector<size_t> off;
  for (size_t i = 0; i < s.size();) {
    uint32_t c;
    int l = get_utf8(s, i, c);
    cp.push_back(c);
    off.push_back(i);
    i += (size_t)l;
  }
  off.push_back(s.size());
  const size_t n = cp.size();
  std::vector<Cls> k(n);
  for (size_t i = 0; i < n; i++) k[i] = cls(cp[i]);
  auto LM = [&](size_t i) { return i < n && (k[i] == C_L || k[i] == C_M); };
  std::vector<std::string> out;
  size_t i = 0;
  while (i < n) {
    size_t e = i;
    // 1. contractions (case-insensitive)
    if (cp[i] == '\'' && i + 1 < n) {
      auto lc = [&](size_t p) { return p < n && cp[p] < 128 ? (uint32_t)tolower((int)cp[p]) : 0u; };
      uint32_t a = lc(i + 1), b = lc(i + 2);
      if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
      else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
    }
    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (e == i) {
      size_t j = i;
      if (!(cp[i] == '\r' || cp[i] == '\n' || k[i] == C_L || k[i] == C_N) && LM(i + 1)) j = i + 1;
      if (LM(j)) {
        while (LM(j)) j++;
        e = j;
      }
    }
    // 3. \p{N}
    if (e == i && k[i] == C_N) e = i + 1;
    // 4. ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
    if (e == i) {
      size_t j = i;
      if (cp[j] == ' ') j++;
      size_t st = j;
      while (j < n && k[j] == C_O) j++;
      if (j > st) {
        while (j < n && (cp[j] == '\r' || cp[j] == '\n')) j++;
        e = j;
      }
    }
    if (e == i && k[i] == C_S) {
      size_t j = i;
      while (j < n && k[j] == C_S) j++;
      // 5. \s*[\r\n]+
      size_t q = j;
      for (size_t t = j; t > i; t--)
        if (cp[t - 1] == '\r' || cp[t - 1] == '\n') { q = t - 1; break; }
      if (q < j) e = q + 1;
      // 6. \s+(?!\S)
      else if (j == n) e = j;
      else if (j - i >= 2) e = j - 1;
      // 7. \s+
      else e = j;
    }
    if (e == i) e = i + 1;  // unreachable fallback
    out.push_back(s.substr(off[i], off[e] - off[i]));
    i = e;
  }
  return out;
}

void Tokenizer::bpe(const std::string &word, std::vector<int32_t> &out) const {
  auto it = cache_.find(word);
  if (it != cache_.end()) {
    out.insert(out.end(), it->second.begin(), it->second.end());
    return;
  }
  // symbols = mapped code points (byte-level) or raw UTF-8 chars (metaspace)
  std::vector<std::string> sym;
  if (bytelevel_) {
    for (unsigned char b : word) {
      std::string x;
      put_utf8(x, byte2cp_[b]);
      sym.push_back(x);
    }
  } else {
    for (size_t i = 0; i < word.size();) {
      uint32_t c;
      int l = get_utf8(word, i, c);
      sym.push_back(word.substr(i, (size_t)l));
      i += (size_t)l;
    }
  }
  while (sym.size() > 1) {
    int best = INT_MAX;
    size_t bi = 0;
    for (size_t i = 0; i + 1 < sym.size(); i++) {
      auto m = merge_rank_.find(sym[i] + " " + sym[i + 1]);
      if (m != merge_rank_.end() && m->second < best) { best = m->second; bi = i; }
    }
    if (best == INT_MAX) break;
    std::string a = sym[bi], b = sym[bi + 1];
    std::vector<std::string> ns;
    for (size_t i = 0; i < sym.size(); i++) {
      if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) { ns.push_back(a + b); i++; }
      else ns.push_back(sym[i]);
    }
    sym.swap(ns);
  }
  std::vector<int32_t> ids;
  for (auto &x : sym) {
    auto t = tok2id_.find(x);
    if (t != tok2id_.end()) { ids.push_back(t->second); continue; }
    // byte fallback (SentencePiece) or unknown
    for (unsigned char b : x) {
      char buf[8];
      snprintf(buf, sizeof buf, "<0x%02X>", b);
      auto f = tok2id_.find(buf);
      if (f != tok2id_.end()) ids.push_back(f->second);
    }
  }
  cache_[word] = ids;
  out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
  std::vector<int32_t> out;
  if (arch_.rfind("gemma", 0) == 0) out.push_back(2);  // <bos>
  size_t i = 0, seg = 0;
  auto flush = [&](size_t end) {
    if (end <= seg) return;
    std::string part = text.substr(seg, end - seg);
    if (bytelevel_) {
      for (auto &w : pretokenize(part)) bpe(w, out);
    } else {
      // metaspace: spaces -> U+2581, split before each "▁"
      std::string ms;
      for (char ch : part) {
        if (ch == ' ') ms += "\xe2\x96\x81";
        else ms += ch;
      }
      size_t p = 0;
      while (p < ms.size()) {
        size_t q = ms.find("\xe2\x96\x81", p + 1);
        if (q == std::string::npos) q = ms.size();
        bpe(ms.substr(p, q - p), out);
        p = q;
      }
    }
  };
  while (i < text.size()) {
    bool hit = false;
    for (auto &a : added_) {
      if (!a.first.empty() && text.compare(i, a.first.size(), a.first) == 0) {
        flush(i);
        out.push_back(a.second);
        i += a.first.size();
        seg = i;
        hit = true;
        break;
      }
    }
    if (!hit) i++;
  }
  flush(text.size());
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
  std::string out;
  for (int32_t id : ids) {
    if (id < 0 || (size_t)id >= id2tok_.size()) continue;
    const std::string &t = id2tok_[(size_t)id];
    if (is_added_[(size_t)id]) { out += t; continue; }
    if (bytelevel_) {
      for (size_t i = 0; i < t.size();) {
        uint32_t c;
        int l = get_utf8(t, i, c);
        auto b = cp2byte_.find(c);
        if (b != cp2byte_.end()) out += (char)b->second;
        i += (size_t)l;
      }
    } else {
      if (t.size() == 6 && t.compare(0, 3, "<0x") == 0) {
        out += (char)strtol(t.substr(3, 2).c_str(), nullptr, 16);
        continue;
      }
      for (size_t i = 0; i < t.size(); i++) {
        if (t.compare(i, 3, "\xe2\x96\x81") == 0) { out += ' '; i += 2; }
        else out += t[i];
      }
    }
  }
  return out;
}

std::string Tokenizer::chat(const std::string &user) const {
  if (arch_.rfind("gemma", 0) == 0) return "<start_of_turn>user\n" + user + "<end_of_turn>\n<start_of_turn>model\n";
  return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

}  // namespace nl
