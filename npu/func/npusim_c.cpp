// C ABI around the functional model, used by the host-emulation runtime
// (libnpu on x86) and by Python tests via ctypes.
#include <cstring>
#include "npusim.h"

using namespace npu;

namespace {
struct Handle {
  IdentityMem mem;
  Sim sim{&mem};
};
}  // namespace

extern "C" {
void *npusim_new(void) { return new Handle(); }
void npusim_free(void *h) { delete static_cast<Handle *>(h); }
void npusim_exec(void *h, const void *descs, unsigned long long count) {
  static_cast<Handle *>(h)->sim.exec_many((uint64_t)(uintptr_t)descs, count);
}
void npusim_setr(void *h, unsigned idx, unsigned long long v) { static_cast<Handle *>(h)->sim.preg[idx % NPU_NUM_PREGS] = v; }
unsigned long long npusim_getr(void *h, unsigned idx) { return static_cast<Handle *>(h)->sim.preg[idx % NPU_NUM_PREGS]; }
unsigned long long npusim_perf(void *h, unsigned idx) { return static_cast<Handle *>(h)->sim.perf_read(idx); }
void npusim_perf_reset(void *h) { memset(static_cast<Handle *>(h)->sim.perf, 0, sizeof(static_cast<Handle *>(h)->sim.perf)); }
unsigned long long npusim_error(void *h) { return static_cast<Handle *>(h)->sim.error; }
void npusim_set_threads(void *h, int n) { static_cast<Handle *>(h)->sim.threads = n; }
// A-buffer bytes per row of the modelled NPU (a power of two; NpuParams.abufBytes)
void npusim_set_abuf(void *h, unsigned bytes) { static_cast<Handle *>(h)->sim.abuf_bytes = bytes; }
}
