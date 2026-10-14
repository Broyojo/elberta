// File I/O for npu-llm: mmap, HF safetensors reader, the .npullm model format
// and numeric conversion helpers (bf16 / f16 / f32).
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "json.h"

namespace nl {

// ------------------------------------------------------------------ numerics
float bf16_to_f32(uint16_t h);
uint16_t f32_to_bf16(float f);  // RNE
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);   // RNE

// ------------------------------------------------------------------ mmap ----
struct MMap {
  void *base = nullptr;
  size_t size = 0;
  int fd = -1;
  explicit MMap(const std::string &path);
  ~MMap();
  MMap(const MMap &) = delete;
  MMap &operator=(const MMap &) = delete;
};

// --------------------------------------------------------- safetensors ------
struct StTensor {
  std::string dtype;            // "BF16", "F32", "F16", ...
  std::vector<int64_t> shape;
  const uint8_t *data = nullptr;
  size_t nbytes = 0;
  int64_t numel() const;
  // element i as float
  float at(int64_t i) const;
  std::vector<float> to_f32() const;
};

class SafeTensors {
 public:
  // dir with *.safetensors (+ optional model.safetensors.index.json) or one file
  explicit SafeTensors(const std::string &path);
  ~SafeTensors();
  bool has(const std::string &name) const { return t_.count(name) != 0; }
  const StTensor &get(const std::string &name) const;
  std::vector<std::string> names() const;

 private:
  std::vector<MMap *> maps_;
  std::map<std::string, StTensor> t_;
};

// ------------------------------------------------------------- .npullm -----
// Layout: "NPULLM01" | u64 header_len | header JSON | pad to 4096 | blobs.
// Every blob is 4096-byte aligned (mmap'd pointers are directly usable as NPU
// operands: unified, virtually addressed memory).
// Tensor dtypes: "f32", "bf16", "f16", "q8", "q4" (q4/q8: data [N, K/2 or K]
// bytes + "soff" fp16 block-32 scales [N, K/32]), "i32", "u8".
struct NlTensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  const uint8_t *data = nullptr;   // payload (packed ints for q4/q8)
  const uint16_t *scales = nullptr; // fp16 block scales (q4/q8)
  size_t nbytes = 0, sbytes = 0;
  int64_t rows() const { return shape.empty() ? 0 : shape[0]; }
  int64_t cols() const { return shape.size() < 2 ? 1 : shape[1]; }
  int64_t numel() const;
};

class NlWriter {
 public:
  explicit NlWriter(const std::string &path);
  // add a tensor; payload/scales copied into the output (streamed at finish)
  void add(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape,
           std::vector<uint8_t> data, std::vector<uint8_t> scales = {});
  void alias(const std::string &name, const std::string &target);
  Json &config() { return config_; }
  void finish();
  size_t bytes() const { return total_; }

 private:
  std::string path_;
  Json config_ = Json::object();
  struct Item {
    std::string name, dtype, alias;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data, scales;
  };
  std::vector<Item> items_;
  size_t total_ = 0;
};

class NlModel {
 public:
  explicit NlModel(const std::string &path);
  ~NlModel();
  const Json &config() const { return cfg_; }
  bool has(const std::string &n) const { return t_.count(n) != 0; }
  const NlTensor &get(const std::string &n) const;
  const std::map<std::string, NlTensor> &tensors() const { return t_; }
  size_t file_bytes() const;

 private:
  MMap *map_ = nullptr;
  Json cfg_;
  std::map<std::string, NlTensor> t_;
};

// ------------------------------------------------------------ quantisers ---
// rows of w [N, K] (f32), blocks of 32 along K.  Q4: GGML Q4_0 RTN (d = signed
// max / -8, q = clamp(rne(x/d), -8, 7), element 2i in the low nibble); "search"
// additionally tries a grid of scales (+7 mapping) with a least-squares refit
// (same format); "qat" tries only d = max/-8 and max/7 (+ refit), which recovers
// the grid of QAT q4_0 checkpoints.  mode: 0 rtn, 1 search, 2 qat.  Q8: d = amax/127.
void quant_q4(const float *w, int64_t N, int64_t K, uint8_t *q, uint16_t *s, int mode);
void quant_q8(const float *w, int64_t N, int64_t K, int8_t *q, uint16_t *s);

}  // namespace nl
