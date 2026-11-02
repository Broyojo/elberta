// Descriptor graphs: a command buffer of NPU descriptors captured once and
// replayed many times.  Per-step dynamic values (KV length, cache write
// addresses, causal offsets, recurrent-state slots) live in P-registers that
// descriptors reference through their indirect-slot mask; the CPU updates them
// with npu.setr (and in-stream ADDR descriptors advance them layer by layer).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "npu_desc.h"
#include "npu_isa.h"

namespace nl {

// ----------------------------------------------------------------- arena ----
class Arena {
 public:
  ~Arena();
  void *alloc(size_t bytes, size_t align = 64);  // zero-initialised
  template <class T> T *alloc_t(size_t n) { return static_cast<T *>(alloc(n * sizeof(T))); }
  size_t used() const { return used_; }

 private:
  struct Blk { uint8_t *p; size_t cap, off; };
  std::vector<Blk> blks_;
  size_t used_ = 0;
};

// -------------------------------------------------------------- graph -------
struct Ind {
  int slot, preg;
};

struct GemmOp {
  int64_t M = 0, N = 0, K = 0, batch = 1, bdiv = 1;
  const void *A = nullptr, *SA = nullptr, *B = nullptr, *SB = nullptr;
  void *C = nullptr;
  const float *bias = nullptr;
  int dtA = NPU_DT_F32, dtB = NPU_DT_F32, dtC = NPU_DT_F32, dtS = NPU_DT_F16;
  unsigned flags = 0;
  int64_t lda = 0, ldb = 0, ldc = 0, ldsa = 0, ldsb = 0;
  int64_t bsA = 0, bsB = 0, bsC = 0, bsSA = 0, bsSB = 0;
  float alpha = 1.f, beta = 0.f;
  const void *svec = nullptr;  // per-batch alpha/beta vector (flags NPU_GF_ALPHA_VEC / NPU_GF_BETA_VEC; no bias)
  int64_t sstride = 0;         // its stride in bytes (0 = 4)
  std::vector<Ind> ind;
};

struct VecOp {
  unsigned fn = 0;
  int64_t rows = 1, cols = 1, batch = 1;
  const void *s0 = nullptr, *s1 = nullptr, *s2 = nullptr;
  void *d = nullptr;
  int dt0 = NPU_DT_F32, dt1 = NPU_DT_F32, dt2 = NPU_DT_F32, dtD = NPU_DT_F32;
  int64_t rs0 = 0, rs1 = 0, rs2 = 0, rsD = 0;
  int64_t cs0 = 1, cs1 = 1, cs2 = 1, csD = 1;
  int64_t bs0 = 0, bs1 = 0, bs2 = 0, bsD = 0;
  float imm0 = 0, imm1 = 0, imm2 = 0, imm3 = 0;
  std::vector<Ind> ind;
};

class Graph {
 public:
  explicit Graph(std::string name) : name_(std::move(name)) {}
  ~Graph();
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  // labelling context for the descriptors that follow
  void label(const std::string &l, int layer = -1);
  int layer() const { return cur_layer_; }

  void gemm(const GemmOp &g);
  void vec(const VecOp &v);
  void copy2d(int64_t rows, int64_t row_bytes, const void *src, void *dst, int64_t src_rs, int64_t dst_rs,
              std::vector<Ind> ind = {});
  void gather(int64_t count, int64_t row_bytes, const void *src, const int32_t *idx, void *dst, int64_t src_rs,
              int64_t dst_rs);
  void addr(int preg, int64_t delta);   // in-stream P[preg] += delta
  void setr(int preg, uint64_t value);  // in-stream P[preg] = value
  void loadr(int preg, const void *addr);  // in-stream P[preg] = *(uint64_t *)addr

  void finalize();                      // copy descriptors into resident (64B aligned) memory
  void run();                           // npu.exec + npu.fence (throws on error)
  size_t size() const { return d_.size(); }
  const std::string &name() const { return name_; }
  const npu_desc_t *descs() const { return buf_; }
  const std::string &desc_label(size_t i) const { return labels_[lab_[i]]; }
  int desc_layer(size_t i) const { return lay_[i]; }

 private:
  npu_desc_t &add();
  void gemm1(const GemmOp &g);  // one descriptor
  std::string name_;
  std::vector<npu_desc_t> d_;
  std::vector<uint16_t> lab_;
  std::vector<int16_t> lay_;
  std::vector<std::string> labels_;
  std::map<std::string, uint16_t> label_ids_;
  uint16_t cur_label_ = 0;
  int cur_layer_ = -1;
  npu_desc_t *buf_ = nullptr;
  size_t bufn_ = 0;  // descriptors in buf_ (VEC ops divided over the VXU engines)
  std::vector<npu_desc_t *> tbuf_;  // per-tile command buffers (tensor-parallel; tiles() > 1)
  std::vector<size_t> tn_;
};

// NL_HWPROF: write the per-descriptor NPU profile now (also written at exit)
void hwprof_dump();

// ------------------------------------------------------------ tracing -------
// Per-descriptor statistics of one executed graph run.  Under host emulation
// the run is executed by a private functional-model instance whose memory map
// records the unique 64-byte lines every descriptor reads / writes ("DRAM
// footprint": every descriptor streams its operands once); the model's own
// counters (MACs, lane-ops, stream bytes) are recorded too.
struct DescTrace {
  uint32_t opcode = 0, fn = 0;
  uint64_t M = 0, N = 0, K = 0, batch = 0;
  uint64_t bytes_rd = 0, bytes_wr = 0, macs = 0, fmacs = 0, lane_ops = 0;
  uint64_t uniq_rd = 0, uniq_wr = 0;
  uint32_t dtA = 0, dtB = 0, dtC = 0;
};

struct RunTrace {
  std::string graph, tag;
  Json meta = Json::object();
  std::vector<DescTrace> d;
  const Graph *g = nullptr;
  Json to_json(bool per_desc) const;
  Json totals() const;
};

bool trace_supported();
// run graph g (with the current P-register file) through the tracing model
void run_traced(Graph &g, RunTrace &out);

const char *vec_fn_name(unsigned fn);

}  // namespace nl
