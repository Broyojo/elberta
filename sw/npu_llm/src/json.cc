#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace nl {

static const Json kNull;

bool Json::has(const std::string &k) const {
  if (t != OBJ) return false;
  for (auto &kv : o)
    if (kv.first == k) return true;
  return false;
}

const Json &Json::operator[](const std::string &k) const {
  if (t != OBJ) return kNull;
  for (auto &kv : o)
    if (kv.first == k) return kv.second;
  return kNull;
}

Json &Json::set(const std::string &k, Json v) {
  if (t == NUL) t = OBJ;
  for (auto &kv : o)
    if (kv.first == k) {
      kv.second = std::move(v);
      return kv.second;
    }
  o.emplace_back(k, std::move(v));
  return o.back().second;
}

const std::string &Json::str() const {
  static const std::string empty;
  return t == STR ? s : empty;
}

namespace {
struct Parser {
  const char *p, *e;
  [[noreturn]] void fail(const char *msg) {
    throw std::runtime_error(std::string("json: ") + msg + " near '" + std::string(p, std::min<size_t>(20, e - p)) + "'");
  }
  void ws() {
    while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
  }
  static void put_utf8(std::string &s, uint32_t c) {
    if (c < 0x80) s += (char)c;
    else if (c < 0x800) { s += (char)(0xc0 | (c >> 6)); s += (char)(0x80 | (c & 0x3f)); }
    else if (c < 0x10000) { s += (char)(0xe0 | (c >> 12)); s += (char)(0x80 | ((c >> 6) & 0x3f)); s += (char)(0x80 | (c & 0x3f)); }
    else { s += (char)(0xf0 | (c >> 18)); s += (char)(0x80 | ((c >> 12) & 0x3f)); s += (char)(0x80 | ((c >> 6) & 0x3f)); s += (char)(0x80 | (c & 0x3f)); }
  }
  uint32_t hex4() {
    if (e - p < 4) fail("bad \\u");
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
      char c = *p++;
      v <<= 4;
      if (c >= '0' && c <= '9') v |= c - '0';
      else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
      else fail("bad hex");
    }
    return v;
  }
  std::string string() {
    if (*p != '"') fail("expected string");
    p++;
    std::string s;
    while (true) {
      if (p >= e) fail("unterminated string");
      const char *q = p;
      while (q < e && *q != '"' && *q != '\\') q++;
      s.append(p, q);
      p = q;
      if (p >= e) fail("unterminated string");
      if (*p == '"') { p++; break; }
      p++;  // backslash
      char c = *p++;
      switch (c) {
      case '"': s += '"'; break;
      case '\\': s += '\\'; break;
      case '/': s += '/'; break;
      case 'b': s += '\b'; break;
      case 'f': s += '\f'; break;
      case 'n': s += '\n'; break;
      case 'r': s += '\r'; break;
      case 't': s += '\t'; break;
      case 'u': {
        uint32_t cp = hex4();
        if (cp >= 0xd800 && cp < 0xdc00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
          p += 2;
          uint32_t lo = hex4();
          cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
        }
        put_utf8(s, cp);
        break;
      }
      default: fail("bad escape");
      }
    }
    return s;
  }
  Json value() {
    ws();
    if (p >= e) fail("unexpected end");
    char c = *p;
    if (c == '{') {
      p++;
      Json j = Json::object();
      ws();
      if (*p == '}') { p++; return j; }
      while (true) {
        ws();
        std::string k = string();
        ws();
        if (*p != ':') fail("expected :");
        p++;
        j.o.emplace_back(std::move(k), value());
        ws();
        if (*p == ',') { p++; continue; }
        if (*p == '}') { p++; break; }
        fail("expected , or }");
      }
      return j;
    }
    if (c == '[') {
      p++;
      Json j = Json::array();
      ws();
      if (*p == ']') { p++; return j; }
      while (true) {
        j.a.push_back(value());
        ws();
        if (*p == ',') { p++; continue; }
        if (*p == ']') { p++; break; }
        fail("expected , or ]");
      }
      return j;
    }
    if (c == '"') return Json(string());
    if (!strncmp(p, "true", 4)) { p += 4; return Json(true); }
    if (!strncmp(p, "false", 5)) { p += 5; return Json(false); }
    if (!strncmp(p, "null", 4)) { p += 4; return Json(); }
    if (!strncmp(p, "NaN", 3)) { p += 3; return Json(NAN); }
    if (!strncmp(p, "Infinity", 8)) { p += 8; return Json(INFINITY); }
    if (!strncmp(p, "-Infinity", 9)) { p += 9; return Json(-INFINITY); }
    char *end;
    double v = strtod(p, &end);
    if (end == p) fail("bad value");
    p = end;
    return Json(v);
  }
};
}  // namespace

Json Json::parse(const char *p, size_t n) {
  Parser ps{p, p + n};
  return ps.value();
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void write_file(const std::string &path, const std::string &data) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(data.data(), (std::streamsize)data.size());
}

Json Json::load(const std::string &path) { return parse(read_file(path)); }

static void dump_str(std::string &out, const std::string &s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
    case '"': out += "\\\""; break;
    case '\\': out += "\\\\"; break;
    case '\n': out += "\\n"; break;
    case '\r': out += "\\r"; break;
    case '\t': out += "\\t"; break;
    default:
      if (c < 0x20) {
        char b[8];
        snprintf(b, sizeof b, "\\u%04x", c);
        out += b;
      } else out += (char)c;
    }
  }
  out += '"';
}

void Json::dump_to(std::string &out, int indent, int level) const {
  auto nl = [&](int l) {
    if (indent < 0) return;
    out += '\n';
    out.append((size_t)(indent * l), ' ');
  };
  switch (t) {
  case NUL: out += "null"; break;
  case BOOL: out += b ? "true" : "false"; break;
  case NUM: {
    if (std::isnan(n)) { out += "NaN"; break; }
    if (std::isinf(n)) { out += n > 0 ? "Infinity" : "-Infinity"; break; }
    char buf[40];
    if (n == std::floor(n) && std::fabs(n) < 9.0e15) snprintf(buf, sizeof buf, "%lld", (long long)n);
    else snprintf(buf, sizeof buf, "%.9g", n);
    out += buf;
    break;
  }
  case STR: dump_str(out, s); break;
  case ARR: {
    out += '[';
    bool simple = true;
    for (auto &v : a) if (v.t == ARR || v.t == OBJ) simple = false;
    for (size_t i = 0; i < a.size(); i++) {
      if (i) out += simple ? ", " : ",";
      if (!simple) nl(level + 1);
      a[i].dump_to(out, indent, level + 1);
    }
    if (!simple && !a.empty()) nl(level);
    out += ']';
    break;
  }
  case OBJ: {
    out += '{';
    for (size_t i = 0; i < o.size(); i++) {
      if (i) out += ',';
      nl(level + 1);
      dump_str(out, o[i].first);
      out += indent < 0 ? ":" : ": ";
      o[i].second.dump_to(out, indent, level + 1);
    }
    if (!o.empty()) nl(level);
    out += '}';
    break;
  }
  }
}

std::string Json::dump(int indent) const {
  std::string out;
  dump_to(out, indent, 0);
  return out;
}

}  // namespace nl
