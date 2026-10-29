// Functional (architectural) model of the NPU.  Bit-accurate for the integer
// GEMM paths and for all data movement; transcendental VEC functions use the
// host libm in fp32 (the RTL is checked against these within a ULP budget).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include "npu_isa.h"

namespace npu {

// Memory as seen by the NPU: virtual addresses of the issuing process.
struct Mem {
  virtual ~Mem() = default;
  // Return a host pointer valid for [va, va+n).  The host-emulation backend
  // is an identity map; simulators may copy through a bounce buffer.
  virtual uint8_t *ptr(uint64_t va, size_t n, bool write) = 0;
  virtual void done(uint64_t /*va*/, size_t /*n*/, bool /*write*/) {}
};

struct IdentityMem : Mem {
  uint8_t *ptr(uint64_t va, size_t, bool) override { return reinterpret_cast<uint8_t *>(va); }
};

struct DescStats {
  uint32_t opcode = 0, fn = 0;
  uint64_t M = 0, N = 0, K = 0, batch = 0;  // GEMM shape (or rows/cols for VEC)
  uint64_t bytes_rd = 0, bytes_wr = 0;      // unique bytes touched
  uint64_t bytes_a = 0, bytes_b = 0, bytes_c = 0;  // GEMM operand footprints
  uint64_t macs = 0, fmacs = 0, vec_elems = 0;
  uint32_t dtA = 0, dtB = 0, dtC = 0;
};

class Sim {
 public:
  explicit Sim(Mem *mem) : mem_(mem) {}
  uint64_t preg[NPU_NUM_PREGS] = {};
  uint64_t perf[NPU_PERF_NUM] = {};
  uint64_t error = 0;
  int threads = 0;  // 0 = OpenMP default
  // A-buffer bytes per row of the modelled NPU (NpuParams.abufBytes): a GEMM with K * elemsize(A) above it is
  // rejected with NPU_ERR_ENGINE, as by the RTL
  uint32_t abuf_bytes = 16384;
  uint32_t mt = 4, nt = 8, lanes = 16;  // reported in NPU_PERF_CAPS only (the model is not cycle-level)
  int akm = 1;  // NPU_CAPS_AKM (0 models an NPU without NPU_GF_A_KM)
  int ldoff = 1;  // NPU_CAPS_LDOFF (VXU LD / ST row offsets)
  int gskip = 1;  // NPU_CAPS_GSKIP (GEMM issue timing only)
  // npu.perf: a counter, or the capability word (NPU_PERF_CAPS)
  uint64_t perf_read(uint64_t idx) const {
    if (idx == NPU_PERF_CAPS) return npu_caps_make((unsigned)__builtin_ctz(abuf_bytes), mt, nt, lanes, 1, akm, ldoff, gskip);
    return idx < NPU_PERF_NUM ? perf[idx] : 0;
  }
  std::function<void(const npu_desc_t &, const DescStats &)> trace;

  void exec(const npu_desc_t &d);
  void exec_many(uint64_t va, uint64_t count);

 private:
  Mem *mem_;
  void gemm(const npu_desc_t &d, DescStats &st);
  void gemm1(const npu_desc_t &d, DescStats &st);  // one A-buffer's worth of K
  void vec(const npu_desc_t &d, DescStats &st);
  void gather(const npu_desc_t &d, DescStats &st);
  void copy2d(const npu_desc_t &d, DescStats &st);
  uint32_t slot(const npu_desc_t &d, unsigned i) const;
  uint64_t addr(const npu_desc_t &d, unsigned i) const;
};

// numeric helpers (shared with tests and the PyTorch backend)
float bf16_to_f32(uint16_t h);
uint16_t f32_to_bf16(float f);  // RNE
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);   // RNE
float load_elem(const uint8_t *p, unsigned dt, int64_t idx);
void store_elem(uint8_t *p, unsigned dt, int64_t idx, float v);
std::string desc_to_string(const npu_desc_t &d);

}  // namespace npu
