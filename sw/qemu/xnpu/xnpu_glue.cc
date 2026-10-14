// libxnpu: Xnpu instruction semantics for QEMU linux-user, on top of the NPU
// functional model (npu/func, libnpusim).  See xnpu.h.
//
// Semantics follow npu/include/npu_isa.h and the host-emulation backend
// (sw/libnpu/npu_host.cc): npu.exec runs the descriptor stream to completion
// (synchronously -- the hardware is asynchronous, but every later GETR/FENCE
// waits for it anyway), npu.fence returns and clears the sticky error status,
// npu.status never reports busy.  The difference to host emulation is the
// memory: descriptors carry guest virtual addresses, translated here through
// QEMU's guest mapping (QMem below) instead of an identity map.
//
// Environment (read by QEMU, i.e. the host process):
//   XNPU_THREADS=n   OpenMP threads of the functional model (default: all)
//   XNPU_STATS=1|stderr|<file>   at process exit print instruction/descriptor
//                    counts (stderr) or append them as one JSON line to <file>
//   XNPU_TRACE=1     one stderr line per npu.exec
#include "xnpu.h"

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "npusim.h"

namespace {

xnpu_xlate_fn g_xlate = nullptr;
std::atomic<uint64_t> g_gen{1};  // bumped per npu.exec: invalidates the per-thread translation caches

// Per host thread (the vCPU thread and the model's OpenMP workers): the last
// validated guest range.  Element-wise VEC accesses call Mem::ptr per element.
struct XlCache {
  uint64_t gen = 0, lo = 0, hi = 0;
  bool w = false;
  uint8_t *host = nullptr;  // host address of lo
};
thread_local XlCache tl_cache;

constexpr uint64_t PG = 4096;

struct QMem : npu::Mem {
  std::atomic<bool> fault{false};
  std::atomic<uint64_t> fault_va{0};
  std::mutex bounce_mu;
  std::vector<void *> bounce;
  uint64_t zero_len_sink = 0;

  uint8_t *ptr(uint64_t va, size_t n, bool write) override {
    // zero-length operands (e.g. K = 0 GEMM rows, empty tensors with a null
    // data pointer) are never dereferenced: no translation, no fault
    if (n == 0) return reinterpret_cast<uint8_t *>(&zero_len_sink);
    XlCache &c = tl_cache;
    const uint64_t gen = g_gen.load(std::memory_order_relaxed);
    const uint64_t end = va + n;
    if (c.gen == gen && va >= c.lo && end <= c.hi && end > va && (c.w || !write))
      return c.host + (va - c.lo);
    // slow path: check the page-rounded range against QEMU's page flags
    uint64_t lo = va & ~(PG - 1), hi = (end + PG - 1) & ~(PG - 1);
    void *p = (end > va && hi > lo) ? g_xlate(lo, hi - lo, write ? 1 : 0) : nullptr;
    if (!p) {
      bool expected = false;
      if (fault.compare_exchange_strong(expected, true)) fault_va = va;
      // reads see zeros, writes go to a scratch buffer (freed after the exec)
      void *b = calloc(n, 1);
      if (!b) {
        fprintf(stderr, "[xnpu] fatal: faulting access of %zu bytes at 0x%llx\n", n, (unsigned long long)va);
        abort();
      }
      std::lock_guard<std::mutex> g(bounce_mu);
      bounce.push_back(b);
      return static_cast<uint8_t *>(b);
    }
    c.gen = gen;
    c.lo = lo;
    c.hi = hi;
    c.w = write;
    c.host = static_cast<uint8_t *>(p);
    return c.host + (va - lo);
  }

  void release() {
    std::lock_guard<std::mutex> g(bounce_mu);
    for (void *b : bounce) free(b);
    bounce.clear();
  }
};

struct Stats {
  uint64_t insn[8] = {};      // per funct7 (NPU_F_*), [7] = unused
  uint64_t descs_by_op[256] = {};
  uint64_t descs = 0, bytes_rd = 0, bytes_wr = 0, macs = 0, fmacs = 0, vec = 0;
  uint64_t faults = 0;
  double exec_s = 0;
};

struct Npu {
  QMem mem;
  npu::Sim sim{&mem};
  std::recursive_mutex mu;
  Stats st;
  bool trace = false;
  std::once_flag exit_once;
  Npu() {
    if (const char *t = getenv("XNPU_THREADS")) sim.threads = atoi(t);
    if (const char *t = getenv("XNPU_TRACE")) trace = atoi(t) != 0;
    // cumulative counters (the guest-visible perf counters can be reset)
    sim.trace = [this](const npu_desc_t &, const npu::DescStats &s) {
      st.descs_by_op[s.opcode & 0xff]++;
      st.descs++;
      st.bytes_rd += s.bytes_rd;
      st.bytes_wr += s.bytes_wr;
      st.macs += s.macs;
      st.fmacs += s.fmacs;
      st.vec += s.vec_elems;
    };
  }
};

Npu &npu_dev() {
  static Npu *n = new Npu();  // never destroyed (QEMU leaves through exit_group)
  return *n;
}

void exec(Npu &n, uint64_t va, uint64_t count) {
  // The model's OpenMP workers are host threads unknown to QEMU: they must
  // never receive the (guest-directed) asynchronous signals QEMU handles.
  // Threads inherit the creating thread's mask, so block those signals while
  // the model runs (the pool is created inside exec_many).
  sigset_t all, old;
  sigfillset(&all);
  for (int s : {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP}) sigdelset(&all, s);
  pthread_sigmask(SIG_BLOCK, &all, &old);
  g_gen.fetch_add(1, std::memory_order_relaxed);
  n.mem.fault = false;
  auto t0 = std::chrono::steady_clock::now();
  uint64_t d0 = n.st.descs;
  n.sim.exec_many(va, count);
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  n.st.exec_s += dt;
  if (n.mem.fault) {
    n.sim.error |= XNPU_ERR_FAULT;
    n.st.faults++;
    fprintf(stderr, "[xnpu] access fault at guest VA 0x%llx (npu.exec of %llu descriptors at 0x%llx)\n",
            (unsigned long long)n.mem.fault_va.load(), (unsigned long long)count, (unsigned long long)va);
  }
  n.mem.release();
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  if (n.trace)
    fprintf(stderr, "[xnpu] exec va=0x%llx n=%llu ran=%llu %.3f ms err=0x%llx\n", (unsigned long long)va,
            (unsigned long long)count, (unsigned long long)(n.st.descs - d0), dt * 1e3,
            (unsigned long long)n.sim.error);
}

std::string cmdline() {
  std::string s;
  if (FILE *f = fopen("/proc/self/cmdline", "rb")) {
    int ch;
    while ((ch = fgetc(f)) != EOF) s += ch ? (ch == '"' || ch == '\\' ? ' ' : (char)ch) : ' ';
    fclose(f);
  }
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

}  // namespace

extern "C" {

void xnpu_init(xnpu_xlate_fn xlate) {
  if (!g_xlate) g_xlate = xlate;
}

uint64_t xnpu_insn(unsigned funct7, uint64_t rs1, uint64_t rs2) {
  Npu &n = npu_dev();
  std::lock_guard<std::recursive_mutex> g(n.mu);
  n.st.insn[funct7 & 7]++;
  switch (funct7) {
  case NPU_F_EXEC:
    if (rs2) exec(n, rs1, rs2);
    return 0;
  case NPU_F_SETR:
    n.sim.preg[rs2 % NPU_NUM_PREGS] = rs1;
    return 0;
  case NPU_F_GETR:
    return n.sim.preg[rs1 % NPU_NUM_PREGS];
  case NPU_F_FENCE: {
    uint64_t e = n.sim.error;
    n.sim.error = 0;  // reported once per fence (as in sw/libnpu/npu_host.cc)
    return e;
  }
  case NPU_F_STATUS:
    return (n.sim.error & 0xffff) << 48;  // never busy, nothing outstanding
  case NPU_F_CFG:
    if (rs2 == NPU_CFG_PERF_RESET) memset(n.sim.perf, 0, sizeof(n.sim.perf));
    return 0;  // NPU_CFG_CTRL / NPU_CFG_TLB_FLUSH: nothing to do
  case NPU_F_PERF:
    return rs1 < NPU_PERF_NUM ? n.sim.perf[rs1] : 0;
  default:
    return 0;
  }
}

void xnpu_exit(void) {
  const char *where = getenv("XNPU_STATS");
  if (!where || !*where || !strcmp(where, "0")) return;
  Npu &n = npu_dev();
  std::call_once(n.exit_once, [&] {
    std::lock_guard<std::recursive_mutex> g(n.mu);
    const Stats &s = n.st;
    uint64_t tot = 0;
    for (uint64_t c : s.insn) tot += c;
    if (!tot) return;  // process never used the NPU
    const uint64_t *o = s.descs_by_op;
    char buf[2048];
    snprintf(buf, sizeof buf,
             "{\"pid\": %d, \"xnpu_insns\": %llu, \"exec\": %llu, \"setr\": %llu, \"getr\": %llu, "
             "\"fence\": %llu, \"status\": %llu, \"cfg\": %llu, \"perf\": %llu, \"descs\": %llu, "
             "\"descs_gemm\": %llu, \"descs_vec\": %llu, \"descs_gather\": %llu, \"descs_copy2d\": %llu, "
             "\"descs_other\": %llu, \"bytes_rd\": %llu, \"bytes_wr\": %llu, \"macs\": %llu, \"fmacs\": %llu, "
             "\"vec_lane_ops\": %llu, \"faults\": %llu, \"exec_s\": %.3f, \"cmd\": \"%s\"}",
             (int)getpid(), (unsigned long long)tot, (unsigned long long)s.insn[NPU_F_EXEC],
             (unsigned long long)s.insn[NPU_F_SETR], (unsigned long long)s.insn[NPU_F_GETR],
             (unsigned long long)s.insn[NPU_F_FENCE], (unsigned long long)s.insn[NPU_F_STATUS],
             (unsigned long long)s.insn[NPU_F_CFG], (unsigned long long)s.insn[NPU_F_PERF],
             (unsigned long long)s.descs, (unsigned long long)o[NPU_OP_GEMM], (unsigned long long)o[NPU_OP_VEC],
             (unsigned long long)o[NPU_OP_GATHER], (unsigned long long)o[NPU_OP_COPY2D],
             (unsigned long long)(s.descs - o[NPU_OP_GEMM] - o[NPU_OP_VEC] - o[NPU_OP_GATHER] - o[NPU_OP_COPY2D]),
             (unsigned long long)s.bytes_rd, (unsigned long long)s.bytes_wr, (unsigned long long)s.macs,
             (unsigned long long)s.fmacs, (unsigned long long)s.vec, (unsigned long long)s.faults, s.exec_s,
             cmdline().substr(0, 600).c_str());
    if (!strcmp(where, "1") || !strcmp(where, "stderr")) {
      fprintf(stderr, "[xnpu] %s\n", buf);
    } else if (FILE *f = fopen(where, "a")) {
      fprintf(f, "%s\n", buf);
      fclose(f);
    }
  });
}

}  // extern "C"
