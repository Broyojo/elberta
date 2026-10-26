// Host emulation of the Xnpu custom instructions (npu_rocc.h) on non-RISC-V
// hosts (x86-64 / AArch64): every instruction is forwarded to the functional
// model (npu/func) with an identity memory map, which is exactly the unified,
// coherent, virtually-addressed memory model of the SoC -- any pointer of the
// process is a valid NPU operand.
//
// npu.exec is executed synchronously here (the hardware runs it
// asynchronously); npu.fence therefore only has to report the sticky error
// status.  Extra host-only entry points (npu_host_*) expose the model's
// per-descriptor trace and thread count; they do not exist on the real chip.
// Multi-tile SoCs have one NPU per hart; here a thread selects the NPU tile its
// instructions go to with npu_host_set_tile (default tile 0), like a thread
// pinned to a hart.  All tiles share the identity memory map.
#if !defined(__riscv)
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "npu_host.h"
#include "npu_rocc.h"
#include "npusim.h"

namespace {
struct Host {
  npu::IdentityMem mem;
  npu::Sim sim{&mem};
  std::recursive_mutex mu;
  npu_host_trace_fn trace_fn = nullptr;
  void *trace_ctx = nullptr;
};
constexpr unsigned kMaxTiles = 16;
thread_local unsigned cur_tile = 0;
Host &host() {
  static Host *tiles[kMaxTiles] = {};
  static std::mutex mu;
  Host *h = __atomic_load_n(&tiles[cur_tile], __ATOMIC_ACQUIRE);
  if (!h) {
    std::lock_guard<std::mutex> g(mu);
    if (!tiles[cur_tile]) {
      h = new Host();
      // NPU_ABUF_BYTES models an NPU configuration with a smaller A buffer (NpuParams.abufBytes)
      if (const char *e = getenv("NPU_ABUF_BYTES")) h->sim.abuf_bytes = (uint32_t)atoll(e);
      if (cur_tile) h->sim.threads = tiles[0] ? tiles[0]->sim.threads : 0;
      __atomic_store_n(&tiles[cur_tile], h, __ATOMIC_RELEASE);
    }
    h = tiles[cur_tile];
  }
  return *h;
}
}  // namespace

extern "C" {

void npu_exec(const void *descs, uint64_t n) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  h.sim.exec_many((uint64_t)(uintptr_t)descs, n);
}

void npu_setr(unsigned idx, uint64_t v) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  h.sim.preg[idx % NPU_NUM_PREGS] = v;
}

uint64_t npu_getr(unsigned idx) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  return h.sim.preg[idx % NPU_NUM_PREGS];
}

uint64_t npu_fence(void) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  uint64_t e = h.sim.error;
  h.sim.error = 0;  // error status is reported once per fence
  return e;
}

uint64_t npu_status(void) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  return (h.sim.error & 0xffff) << 48;  // never busy, nothing outstanding
}

void npu_cfg(unsigned key, uint64_t v) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  if (key == NPU_CFG_PERF_RESET) memset(h.sim.perf, 0, sizeof(h.sim.perf));
  (void)v;
}

uint64_t npu_perf(unsigned idx) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  return h.sim.perf_read(idx);
}

// ------------------------------------------------------------ host only --
void npu_host_set_threads(int n) { host().sim.threads = n; }
void npu_host_set_tile(unsigned t) { cur_tile = t % kMaxTiles; }

void npu_host_set_trace(npu_host_trace_fn fn, void *ctx) {
  Host &h = host();
  std::lock_guard<std::recursive_mutex> g(h.mu);
  h.trace_fn = fn;
  h.trace_ctx = ctx;
  if (!fn) {
    h.sim.trace = nullptr;
    return;
  }
  h.sim.trace = [&h](const npu_desc_t &d, const npu::DescStats &st) {
    npu_host_desc_rec_t r;
    r.opcode = st.opcode;
    r.fn = st.fn;
    r.flags = NPU_D_FLAGS(d.s[0]);
    r.x = NPU_D_X(d.s[0]);
    r.M = st.M; r.N = st.N; r.K = st.K; r.batch = st.batch;
    r.bytes_rd = st.bytes_rd; r.bytes_wr = st.bytes_wr;
    r.macs = st.macs; r.fmacs = st.fmacs; r.vec_elems = st.vec_elems;
    if (h.trace_fn) h.trace_fn(&r, h.trace_ctx);
  };
}

int npu_host_is_emulated(void) { return 1; }
}
#endif
