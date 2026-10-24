#include "fileio.h"

#if !defined(NPU_BAREMETAL)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#if !defined(NPU_BAREMETAL)
#include <dirent.h>
#endif
#include <stdexcept>

namespace nl {

// ------------------------------------------------------------------ numerics
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

float bf16_to_f32(uint16_t h) { return u2f((uint32_t)h << 16); }
uint16_t f32_to_bf16(float f) {
  uint32_t u = f2u(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
float f16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      int sh = 0;
      while (!(m & 0x400)) { m <<= 1; sh++; }
      m &= 0x3ff;
      u = s | ((uint32_t)(127 - 15 + 1 - sh) << 23) | (m << 13);
    }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 127 - 15) << 23) | (m << 13);
  return u2f(u);
}
uint16_t f32_to_f16(float f) {
  uint32_t u = f2u(f);
  uint16_t s = (uint16_t)((u >> 16) & 0x8000);
  uint32_t a = u & 0x7fffffffu;
  if (a > 0x7f800000u) return s | 0x7e00;
  if (a >= 0x477ff000u) return s | 0x7c00;
  if (a < 0x33000001u) return s;
  int e = (int)(a >> 23) - 127;
  uint32_t m = (a & 0x7fffff) | 0x800000;
  if (e < -14) {
    int sh = -14 - e + 13;
    uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return s | (uint16_t)r;
  }
  uint32_t r = m >> 13, rem = m & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
  uint32_t ee = (uint32_t)(e + 15);
  if (r & 0x800) { r >>= 1; ee++; }
  if (ee >= 31) return s | 0x7c00;
  return s | (uint16_t)(ee << 10) | (uint16_t)(r & 0x3ff);
}

// ------------------------------------------------------------------ mmap ----
#if defined(NPU_BAREMETAL)
// bare metal (no file system): the model is linked into the image (bm/embed.S) and opened as "embedded"
extern "C" const uint8_t npullm_blob_start[], npullm_blob_end[];
MMap::MMap(const std::string &path) {
  if (path != "embedded") throw std::runtime_error("bare metal: only the embedded model is available");
  base = const_cast<uint8_t *>(npullm_blob_start);
  size = (size_t)(npullm_blob_end - npullm_blob_start);
}
MMap::~MMap() {}
#else
MMap::MMap(const std::string &path) {
  fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat st;
  fstat(fd, &st);
  size = (size_t)st.st_size;
  // read-only shared mapping: on a DAX file system (the FPGA's pmem model region) the weights are mapped in place;
  // RISC-V Linux 6.12 mis-accounts private DAX mappings ("Bad page map" when they are torn down). The proxy kernel
  // only maps files MAP_PRIVATE, hence the fallback.
#ifdef MAP_POPULATE
  const int pop = MAP_POPULATE;
#else
  const int pop = 0;  // (macOS host emulation)
#endif
  base = mmap(nullptr, size, PROT_READ, MAP_SHARED | pop, fd, 0);
  if (base == MAP_FAILED) base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE | pop, fd, 0);
  if (base == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
#if defined(__riscv)
  // the NPU reads weights in place but cannot take page faults: make every page present even where the
  // kernel has no MAP_POPULATE / mlockall (e.g. the RISC-V proxy kernel)
  volatile const uint8_t *b = static_cast<const uint8_t *>(base);
  for (size_t o = 0; o < size; o += 4096) (void)b[o];
#endif
}
MMap::~MMap() {
  if (base && base != MAP_FAILED) munmap(base, size);
  if (fd >= 0) close(fd);
}
#endif

// --------------------------------------------------------- safetensors ------
int64_t StTensor::numel() const {
  int64_t n = 1;
  for (auto v : shape) n *= v;
  return n;
}
float StTensor::at(int64_t i) const {
  if (dtype == "BF16") { uint16_t h; memcpy(&h, data + 2 * i, 2); return bf16_to_f32(h); }
  if (dtype == "F16") { uint16_t h; memcpy(&h, data + 2 * i, 2); return f16_to_f32(h); }
  if (dtype == "F32") { float f; memcpy(&f, data + 4 * i, 4); return f; }
  if (dtype == "I8") return (float)(int8_t)data[i];
  throw std::runtime_error("safetensors: unsupported dtype " + dtype);
}
std::vector<float> StTensor::to_f32() const {
  int64_t n = numel();
  std::vector<float> v((size_t)n);
  for (int64_t i = 0; i < n; i++) v[(size_t)i] = at(i);
  return v;
}

static bool ends_with(const std::string &s, const std::string &e) {
  return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

SafeTensors::SafeTensors(const std::string &path) {
  std::vector<std::string> files;
#if defined(NPU_BAREMETAL)
  files.push_back(path);
#else
  struct stat st;
  if (stat(path.c_str(), &st) != 0) throw std::runtime_error("no such path " + path);
  if (S_ISDIR(st.st_mode)) {
    DIR *d = opendir(path.c_str());
    while (dirent *e = readdir(d)) {
      std::string n = e->d_name;
      if (ends_with(n, ".safetensors")) files.push_back(path + "/" + n);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
  } else files.push_back(path);
#endif
  if (files.empty()) throw std::runtime_error("no .safetensors in " + path);
  for (auto &f : files) {
    MMap *m = new MMap(f);
    maps_.push_back(m);
    const uint8_t *b = (const uint8_t *)m->base;
    uint64_t hl;
    memcpy(&hl, b, 8);
    Json h = Json::parse((const char *)b + 8, hl);
    const uint8_t *data0 = b + 8 + hl;
    for (auto &kv : h.o) {
      if (kv.first == "__metadata__") continue;
      StTensor t;
      t.dtype = kv.second["dtype"].str();
      for (auto &x : kv.second["shape"].a) t.shape.push_back(x.i64());
      uint64_t o0 = kv.second["data_offsets"][0].i64(), o1 = kv.second["data_offsets"][1].i64();
      t.data = data0 + o0;
      t.nbytes = o1 - o0;
      t_[kv.first] = t;
    }
  }
}
SafeTensors::~SafeTensors() {
  for (auto *m : maps_) delete m;
}
const StTensor &SafeTensors::get(const std::string &name) const {
  auto it = t_.find(name);
  if (it == t_.end()) throw std::runtime_error("safetensors: missing tensor " + name);
  return it->second;
}
std::vector<std::string> SafeTensors::names() const {
  std::vector<std::string> v;
  for (auto &kv : t_) v.push_back(kv.first);
  return v;
}

// ------------------------------------------------------------- .npullm -----
static const char kMagic[8] = {'N', 'P', 'U', 'L', 'L', 'M', '0', '1'};
static const size_t kAlign = 4096;
static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

int64_t NlTensor::numel() const {
  int64_t n = 1;
  for (auto v : shape) n *= v;
  return n;
}

NlWriter::NlWriter(const std::string &path) : path_(path) {}

void NlWriter::add(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape,
                   std::vector<uint8_t> data, std::vector<uint8_t> scales) {
  Item it;
  it.name = name; it.dtype = dtype; it.shape = shape;
  it.data = std::move(data); it.scales = std::move(scales);
  items_.push_back(std::move(it));
}

void NlWriter::alias(const std::string &name, const std::string &target) {
  Item it;
  it.name = name;
  it.alias = target;
  items_.push_back(std::move(it));
}

void NlWriter::finish() {
  // offsets relative to the start of the data section
  Json tens = Json::object();
  size_t off = 0;
  std::map<std::string, Json> placed;
  for (auto &it : items_) {
    if (!it.alias.empty()) continue;
    Json j = Json::object();
    j.set("dtype", it.dtype);
    Json sh = Json::array();
    for (auto v : it.shape) sh.push(Json(v));
    j.set("shape", sh);
    off = align_up(off, kAlign);
    j.set("off", Json((uint64_t)off));
    j.set("nbytes", Json((uint64_t)it.data.size()));
    off += it.data.size();
    if (!it.scales.empty()) {
      off = align_up(off, 64);
      j.set("soff", Json((uint64_t)off));
      j.set("sbytes", Json((uint64_t)it.scales.size()));
      off += it.scales.size();
    }
    placed[it.name] = j;
    tens.set(it.name, j);
  }
  for (auto &it : items_) {
    if (it.alias.empty()) continue;
    auto p = placed.find(it.alias);
    if (p == placed.end()) throw std::runtime_error("alias to unknown tensor " + it.alias);
    tens.set(it.name, p->second);
  }
  Json hdr = Json::object();
  hdr.set("config", config_);
  hdr.set("tensors", tens);
  std::string hs = hdr.dump();
  size_t data0 = align_up(16 + hs.size(), kAlign);
  FILE *f = fopen(path_.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path_);
  uint64_t hl = hs.size();
  fwrite(kMagic, 1, 8, f);
  fwrite(&hl, 8, 1, f);
  fwrite(hs.data(), 1, hs.size(), f);
  std::vector<uint8_t> zeros(kAlign, 0);
  size_t pos = 16 + hs.size();
  auto pad_to = [&](size_t target) {
    while (pos < target) {
      size_t n = std::min(kAlign, target - pos);
      fwrite(zeros.data(), 1, n, f);
      pos += n;
    }
  };
  for (auto &it : items_) {
    if (!it.alias.empty()) continue;
    const Json &j = placed[it.name];
    pad_to(data0 + (size_t)j["off"].i64());
    fwrite(it.data.data(), 1, it.data.size(), f);
    pos += it.data.size();
    if (!it.scales.empty()) {
      pad_to(data0 + (size_t)j["soff"].i64());
      fwrite(it.scales.data(), 1, it.scales.size(), f);
      pos += it.scales.size();
    }
  }
  pad_to(align_up(pos, 64));
  fclose(f);
  total_ = pos;
}

NlModel::NlModel(const std::string &path) {
  map_ = new MMap(path);
  const uint8_t *b = (const uint8_t *)map_->base;
  if (map_->size < 16 || memcmp(b, kMagic, 8) != 0) throw std::runtime_error(path + ": not an .npullm file");
  uint64_t hl;
  memcpy(&hl, b + 8, 8);
  Json h = Json::parse((const char *)b + 16, hl);
  cfg_ = h["config"];
  const uint8_t *data0 = b + align_up(16 + hl, kAlign);
  for (auto &kv : h["tensors"].o) {
    NlTensor t;
    t.name = kv.first;
    t.dtype = kv.second["dtype"].str();
    for (auto &x : kv.second["shape"].a) t.shape.push_back(x.i64());
    t.data = data0 + kv.second["off"].i64();
    t.nbytes = (size_t)kv.second["nbytes"].i64();
    if (kv.second.has("soff")) {
      t.scales = (const uint16_t *)(data0 + kv.second["soff"].i64());
      t.sbytes = (size_t)kv.second["sbytes"].i64();
    }
    t_[t.name] = t;
  }
}
NlModel::~NlModel() { delete map_; }
const NlTensor &NlModel::get(const std::string &n) const {
  auto it = t_.find(n);
  if (it == t_.end()) throw std::runtime_error("model: missing tensor " + n);
  return it->second;
}
size_t NlModel::file_bytes() const { return map_->size; }

// ------------------------------------------------------------ quantisers ---
static inline float rne(float x) { return ::nearbyintf(x); }

static void q4_block_rtn(const float *x, uint16_t *sd, int8_t *q) {
  int imax = 0;
  float amax = -1.f;
  for (int i = 0; i < 32; i++)
    if (std::fabs(x[i]) > amax) { amax = std::fabs(x[i]); imax = i; }
  float mx = x[imax];
  uint16_t d16 = f32_to_f16(mx / -8.0f);
  float df = f16_to_f32(d16);
  float inv = df != 0.f ? 1.0f / df : 0.f;
  for (int i = 0; i < 32; i++) q[i] = (int8_t)std::min(7.f, std::max(-8.f, rne(x[i] * inv)));
  *sd = d16;
}

static float q4_err(const float *x, float df, int8_t *q) {
  float inv = df != 0.f ? 1.0f / df : 0.f;
  float e = 0;
  for (int i = 0; i < 32; i++) {
    q[i] = (int8_t)std::min(7.f, std::max(-8.f, rne(x[i] * inv)));
    float r = x[i] - q[i] * df;
    e += r * r;
  }
  return e;
}

static void q4_block_search(const float *x, uint16_t *sd, int8_t *q, int ngrid) {
  int imax = 0;
  float amax = -1.f;
  for (int i = 0; i < 32; i++)
    if (std::fabs(x[i]) > amax) { amax = std::fabs(x[i]); imax = i; }
  float mx = x[imax];
  int8_t qt[32];
  float best = INFINITY;
  uint16_t bestd = f32_to_f16(mx / -8.0f);
  for (int i = 0; i <= ngrid; i++) {
    float f = ngrid ? 0.75f + 0.35f * i / ngrid : 1.0f;
    for (float den : {-8.0f, 7.0f}) {
      uint16_t d = f32_to_f16(mx / den * f);
      float err = q4_err(x, f16_to_f32(d), qt);
      float num = 0, dd = 0;
      for (int j = 0; j < 32; j++) { num += x[j] * qt[j]; dd += (float)qt[j] * qt[j]; }
      if (dd > 0) {
        uint16_t d2 = f32_to_f16(num / dd);
        int8_t q2[32];
        float e2 = q4_err(x, f16_to_f32(d2), q2);
        if (e2 < err) { err = e2; d = d2; }
      }
      if (err < best) { best = err; bestd = d; }
    }
  }
  q4_err(x, f16_to_f32(bestd), q);
  *sd = bestd;
}

void quant_q4(const float *w, int64_t N, int64_t K, uint8_t *q, uint16_t *s, int mode) {
  if (K % 32) throw std::runtime_error("quant_q4: K not a multiple of 32");
  const int64_t nb = K / 32;
#pragma omp parallel for schedule(dynamic, 16)
  for (int64_t n = 0; n < N; n++) {
    int8_t qb[32];
    for (int64_t b = 0; b < nb; b++) {
      const float *x = w + n * K + b * 32;
      if (mode == 1) q4_block_search(x, &s[n * nb + b], qb, 40);
      else if (mode == 2) q4_block_search(x, &s[n * nb + b], qb, 0);
      else q4_block_rtn(x, &s[n * nb + b], qb);
      uint8_t *dst = q + n * (K / 2) + b * 16;
      for (int i = 0; i < 16; i++) dst[i] = (uint8_t)((qb[2 * i] & 15) | ((qb[2 * i + 1] & 15) << 4));
    }
  }
}

void quant_q8(const float *w, int64_t N, int64_t K, int8_t *q, uint16_t *s) {
  if (K % 32) throw std::runtime_error("quant_q8: K not a multiple of 32");
  const int64_t nb = K / 32;
#pragma omp parallel for schedule(dynamic, 16)
  for (int64_t n = 0; n < N; n++) {
    for (int64_t b = 0; b < nb; b++) {
      const float *x = w + n * K + b * 32;
      float amax = 0;
      for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[i]));
      uint16_t d16 = f32_to_f16(amax / 127.0f);
      float df = f16_to_f32(d16);
      float inv = df != 0.f ? 1.0f / df : 0.f;
      for (int i = 0; i < 32; i++) q[n * K + b * 32 + i] = (int8_t)std::min(127.f, std::max(-127.f, rne(x[i] * inv)));
      s[n * nb + b] = d16;
    }
  }
}

}  // namespace nl
