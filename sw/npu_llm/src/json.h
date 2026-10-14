// Minimal JSON value / parser / writer (enough for HF config.json,
// safetensors headers, tokenizer.json and the npu-llm file header).
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nl {

struct Json {
  enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o;  // insertion order kept

  Json() = default;
  Json(double v) : t(NUM), n(v) {}
  Json(int v) : t(NUM), n(v) {}
  Json(int64_t v) : t(NUM), n((double)v) {}
  Json(uint64_t v) : t(NUM), n((double)v) {}
  Json(bool v) : t(BOOL), b(v) {}
  Json(const char *v) : t(STR), s(v) {}
  Json(const std::string &v) : t(STR), s(v) {}
  static Json array() { Json j; j.t = ARR; return j; }
  static Json object() { Json j; j.t = OBJ; return j; }

  bool is_null() const { return t == NUL; }
  bool has(const std::string &k) const;
  const Json &operator[](const std::string &k) const;  // NUL json if missing
  Json &set(const std::string &k, Json v);
  const Json &operator[](size_t i) const { return a.at(i); }
  size_t size() const { return t == ARR ? a.size() : o.size(); }
  void push(Json v) { a.push_back(std::move(v)); }

  double num(double def = 0) const { return t == NUM ? n : t == BOOL ? (b ? 1 : 0) : def; }
  int64_t i64(int64_t def = 0) const { return t == NUM ? (int64_t)n : def; }
  const std::string &str() const;
  bool boolean(bool def = false) const { return t == BOOL ? b : t == NUM ? n != 0 : def; }
  // config lookup helpers
  int64_t geti(const std::string &k, int64_t def) const { return has(k) && (*this)[k].t == NUM ? (*this)[k].i64() : def; }
  double getf(const std::string &k, double def) const { return has(k) && (*this)[k].t == NUM ? (*this)[k].n : def; }
  bool getb(const std::string &k, bool def) const { return has(k) ? (*this)[k].boolean(def) : def; }
  std::string gets(const std::string &k, const std::string &def) const {
    return has(k) && (*this)[k].t == STR ? (*this)[k].s : def;
  }

  static Json parse(const char *p, size_t n);
  static Json parse(const std::string &s) { return parse(s.data(), s.size()); }
  static Json load(const std::string &path);
  std::string dump(int indent = -1) const;

 private:
  void dump_to(std::string &out, int indent, int level) const;
};

std::string read_file(const std::string &path);
void write_file(const std::string &path, const std::string &data);

}  // namespace nl
