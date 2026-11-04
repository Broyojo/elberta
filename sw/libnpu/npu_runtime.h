// libnpu runtime: resident microprogram library, command buffers, scratch
// memory and performance counters.  Plain C++17, no dependency on PyTorch, so
// the same code runs under host emulation (x86/ARM, functional model) and on
// riscv64 Linux / bare metal with the real Xnpu instructions.
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "npu_isa.h"

namespace npurt {

// ---------------------------------------------------------------- memory --
void *alloc64(size_t bytes);  // 64-byte aligned host (= NPU) memory
void free64(void *p);

// ------------------------------------------------------- microprograms ----
// Address of the resident copy of library program `fn` (npu_vec_fn id or a
// runtime-extension id from npu_ucode_lib.h).  Every program is padded to
// NPU_UPROG_MAX uops so the VXU's fixed-size program fetch stays in bounds.
// Returns nullptr for unknown ids.
const uint64_t *uprog(unsigned fn);

/** Pin the process (mlockall current+future; NPU_NO_MLOCK skips it) once before the NPU first walks its page
 *  tables, and bind the calling thread to its hart (each hart has its own NPU and P-registers).  riscv Linux
 *  only, no-op elsewhere.  Cmd::submit calls it; direct npu_exec / npu_setr users must call it first. */
void pin_process();

// ------------------------------------------------------- perf counters ----
struct Perf {
  uint64_t v[NPU_PERF_NUM] = {};
  Perf operator-(const Perf &o) const {
    Perf r;
    for (int i = 0; i < NPU_PERF_NUM; i++) r.v[i] = v[i] - o.v[i];
    return r;
  }
};
Perf perf_read();

/** A-buffer bytes per row of this NPU (the longest GEMM A row K * elemsize(A) one descriptor takes): the
 *  NPU_ABUF_BYTES environment variable, else the NPU's capability word (npu.perf NPU_PERF_CAPS), else 16 KiB. */
int64_t abuf_bytes();
/** npu.fence, but on RISC-V Linux first poll npu.status (immediate) until the NPU is idle, yielding between polls: a
 *  blocking fence holds the hart until the reply, so a long job (seconds on the FPGA board) stalls its timer interrupts
 *  and the kernel reports RCU stalls.  The final fence returns the error word and orders the hart's later memory accesses.
 *  NPU_FENCE_BLOCK=1: the plain fence. */
uint64_t fence();

/** The NPU's capability word (npu.perf NPU_PERF_CAPS), 0 if it has none (no NPU_CAPS_MAGIC). */
uint64_t caps();

struct Error : std::runtime_error {
  explicit Error(const std::string &s) : std::runtime_error(s) {}
};

// ------------------------------------------------------- command buffer ---
// Collects descriptors for one operator; submit() issues them with a single
// npu.exec and waits with npu.fence (the CPU may read the results right after,
// memory is coherent).  Scratch buffers and constants live until submit()
// returns.
class Cmd {
 public:
  Cmd() = default;
  ~Cmd();
  Cmd(const Cmd &) = delete;
  Cmd &operator=(const Cmd &) = delete;

  npu_desc_t &add();                 // append a zeroed descriptor
  size_t size() const { return n_; }
  const float *konst(float v);       // resident scalar (for stride-0 broadcast streams)
  const void *konst_bytes(const void *p, size_t n);  // resident small constant blob
  void *scratch(size_t bytes);       // 64B aligned, freed after submit
  void submit();                     // exec + fence; throws npurt::Error on NPU error
  void barrier();                    // explicit ordering point (descriptors already execute in order)
  void truncate(size_t n);           // drop descriptors appended after size()==n (failed kernel attempt)

 private:
  npu_desc_t *descs_ = nullptr;
  size_t n_ = 0, cap_ = 0;
  std::vector<void *> scratch_;
  std::vector<float *> kblocks_;
  size_t kused_ = 0;
};

}  // namespace npurt
