#include "npu_runtime.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#if !defined(NPU_BAREMETAL)
#include <mutex>
#endif
#include <unordered_map>
#if defined(__riscv) && defined(__linux__)
#include <sched.h>
#endif

#include "npu_rocc.h"
#include "npu_ucode_lib.h"

#if defined(__riscv) && defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#endif

namespace npurt {

#if defined(__riscv) && defined(__linux__)
// Buffers of 2 MB and more (the KV cache, attention scores, recurrent state) get their own 2 MB-aligned anonymous
// mapping with transparent huge pages, so the NPU TLB walks once per 2 MB instead of once per 4 KB: on the FPGA SoC a
// Qwen3.5-0.8B decode step at 21k tokens of context took ~54k NPU TLB misses with malloc'd 4 KB pages.
namespace {
constexpr size_t kHuge = 2ull << 20;
std::mutex &huge_mu() { static std::mutex m; return m; }
std::unordered_map<void *, size_t> &huge_maps() { static auto *m = new std::unordered_map<void *, size_t>(); return *m; }
void *alloc_huge(size_t n) {
  size_t len = (n + kHuge - 1) & ~(kHuge - 1);
  void *raw = mmap(nullptr, len + kHuge, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (raw == MAP_FAILED) return nullptr;
  uintptr_t r = (uintptr_t)raw, a = (r + kHuge - 1) & ~(uintptr_t)(kHuge - 1);
  if (a > r) munmap(raw, a - r);                                    // trim to a 2 MB-aligned [a, a + len)
  if (r + len + kHuge > a + len) munmap((void *)(a + len), r + len + kHuge - (a + len));
  madvise((void *)a, len, MADV_HUGEPAGE);
  std::lock_guard<std::mutex> g(huge_mu());
  huge_maps()[(void *)a] = len;
  return (void *)a;
}
bool free_huge(void *p) {
  size_t len;
  {
    std::lock_guard<std::mutex> g(huge_mu());
    auto it = huge_maps().find(p);
    if (it == huge_maps().end()) return false;
    len = it->second;
    huge_maps().erase(it);
  }
  munmap(p, len);
  return true;
}
}  // namespace
#endif

void *alloc64(size_t bytes) {
  void *p = nullptr;
  size_t n = (bytes + 63) & ~(size_t)63;
  if (n == 0) n = 64;
#if defined(__riscv) && defined(__linux__)
  if (n >= kHuge && !getenv("NPU_NO_HUGE") && (p = alloc_huge(n))) return p;
#endif
  if (posix_memalign(&p, 64, n) != 0) throw Error("npu: out of memory");
  return p;
}
#if defined(NPU_BAREMETAL)
void free64(void *p) { if (p) free(((void **)p)[-1]); }  // bm/bm_main.cc posix_memalign keeps the raw pointer below
#elif defined(__riscv) && defined(__linux__)
void free64(void *p) { if (p && !free_huge(p)) free(p); }
#else
void free64(void *p) { free(p); }
#endif

namespace {
struct UprogLib {
  uint64_t *mem = nullptr;  // NPU_UPROG_TABLE_LEN programs x NPU_UPROG_MAX uops, resident
  std::unordered_map<unsigned, const uint64_t *> by_fn;
  UprogLib() {
    mem = static_cast<uint64_t *>(alloc64(sizeof(uint64_t) * NPU_UPROG_MAX * NPU_UPROG_TABLE_LEN));
    memset(mem, 0, sizeof(uint64_t) * NPU_UPROG_MAX * NPU_UPROG_TABLE_LEN);
    for (unsigned i = 0; i < NPU_UPROG_TABLE_LEN; i++) {
      const npu_uprog_entry_t &e = npu_uprog_table[i];
      uint64_t *dst = mem + (size_t)i * NPU_UPROG_MAX;
      memcpy(dst, e.prog, sizeof(uint64_t) * e.len);
      by_fn[e.fn] = dst;
    }
  }
};
UprogLib &lib() {
  static UprogLib *l = new UprogLib();  // never freed: resident for the process lifetime
  return *l;
}
#if defined(NPU_BAREMETAL)
struct NoMutex {  // single hart, no threads (newlib has no std::mutex)
  void lock() {}
  void unlock() {}
};
using SubmitMutex = NoMutex;
#else
using SubmitMutex = std::mutex;
#endif
template <class M> struct Guard {  // std::lock_guard needs gthreads, which bare-metal newlib lacks
  M &m;
  explicit Guard(M &x) : m(x) { m.lock(); }
  ~Guard() { m.unlock(); }
};
SubmitMutex &submit_mu() {
  static SubmitMutex m;
  return m;
}
}  // namespace

const uint64_t *uprog(unsigned fn) {
  auto &l = lib();
  auto it = l.by_fn.find(fn);
  return it == l.by_fn.end() ? nullptr : it->second;
}

Perf perf_read() {
  Perf p;
  for (int i = 0; i < NPU_PERF_NUM; i++) p.v[i] = npu_perf(i);
  return p;
}

uint64_t fence() {
#if defined(__riscv) && defined(__linux__)
  static const bool block = getenv("NPU_FENCE_BLOCK") && atoi(getenv("NPU_FENCE_BLOCK"));
  if (!block)
    for (int i = 0;; i++) {
      const uint64_t st = npu_status();
      if (!((st >> 32) & 1) && !(st & 0xffffffffull)) break;  // sequencer idle, nothing queued
      if (i >= 64) sched_yield();                             // short jobs: spin; long ones: let the kernel run
    }
#endif
  return npu_fence();
}

uint64_t caps() {
  const uint64_t c = npu_perf(NPU_PERF_CAPS);
  return (c >> 48) == NPU_CAPS_MAGIC ? c : 0;
}

int64_t abuf_bytes() {
  if (const char *e = getenv("NPU_ABUF_BYTES")) return atoll(e);
  const uint64_t v = npu_caps_abuf_bytes(caps());
  return v ? (int64_t)v : 16384;
}

Cmd::~Cmd() {
  for (void *p : scratch_) free64(p);
  for (float *b : kblocks_) free64(b);
  if (descs_) free64(descs_);
}

npu_desc_t &Cmd::add() {
  if (n_ == cap_) {
    size_t nc = cap_ ? cap_ * 2 : 16;
    auto *nd = static_cast<npu_desc_t *>(alloc64(nc * sizeof(npu_desc_t)));
    if (n_) memcpy(nd, descs_, n_ * sizeof(npu_desc_t));
    if (descs_) free64(descs_);
    descs_ = nd;
    cap_ = nc;
  }
  npu_desc_t &d = descs_[n_++];
  memset(&d, 0, sizeof(d));
  return d;
}

static constexpr size_t KBLOCK = 256;  // floats per constant block

const float *Cmd::konst(float v) {
  if (kblocks_.empty() || kused_ == KBLOCK) {
    kblocks_.push_back(static_cast<float *>(alloc64(KBLOCK * sizeof(float))));
    kused_ = 0;
  }
  float *p = kblocks_.back() + kused_++;
  *p = v;
  return p;
}

const void *Cmd::konst_bytes(const void *src, size_t n) {
  void *p = scratch(n);
  memcpy(p, src, n);
  return p;
}

void *Cmd::scratch(size_t bytes) {
  void *p = alloc64(bytes);
  scratch_.push_back(p);
  return p;
}

void Cmd::truncate(size_t n) {
  if (n < n_) n_ = n;
}

void Cmd::barrier() {
  npu_desc_t &d = add();
  d.s[0] = NPU_OP_BARRIER;
}

#if defined(__riscv) && defined(__linux__)
// The NPU walks the process page tables but cannot take page faults, so every page it touches must be
// resident and writable-mapped when a command runs. Pin the whole process (current and future mappings)
// before the first submit, as inference runtimes do with --mlock. NPU_NO_MLOCK=1 skips it.
// Every hart of a multi-tile SoC has its own NPU (P-registers, command queue), so the thread that drives one
// must not migrate: it is bound to the hart it runs on (unless its affinity is already a single hart).
void pin_process() {
  // an atomic flag, not std::call_once: pthread_once always issues a futex wake, which the RISC-V proxy
  // kernel (pk) does not implement
  static std::atomic<bool> done{false};
  if (done.exchange(true)) return;
  cpu_set_t cs;
  if (sched_getaffinity(0, sizeof(cs), &cs) == 0 && CPU_COUNT(&cs) > 1) {
    int c = sched_getcpu();
    if (c >= 0) {
      CPU_ZERO(&cs);
      CPU_SET(c, &cs);
      sched_setaffinity(0, sizeof(cs), &cs);
    }
  }
  if (getenv("NPU_NO_MLOCK")) return;
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0)
    fprintf(stderr, "npu: warning: mlockall failed; unpinned pages will fault the NPU (raise RLIMIT_MEMLOCK)\n");
}
#else
void pin_process() {}
#endif

void Cmd::submit() {
  uint64_t err = 0;
  if (n_) {
    pin_process();
    Guard<SubmitMutex> g(submit_mu());
    static const bool trace = getenv("NPU_TRACE_DESCS") != nullptr;  // debugging: every descriptor to stderr
    if (trace)
      for (size_t i = 0; i < n_; i++) {
        const uint64_t *w = reinterpret_cast<const uint64_t *>(&descs_[i]);
        fprintf(stderr, "desc %zu @%p:", i, (const void *)&descs_[i]);
        for (size_t j = 0; j < sizeof(npu_desc_t) / 8; j++) fprintf(stderr, " %016llx", (unsigned long long)w[j]);
        fprintf(stderr, "\n");
      }
    // debugging knobs (FPGA bring-up): NPU_DBG_PRE / NPU_DBG_POST = spin iterations before exec / after the fence,
    // NPU_DBG_REFENCE = a second fence, NPU_DBG_STATUS = report when npu.status still shows work after the fence
    static const long dbg_pre = getenv("NPU_DBG_PRE") ? atol(getenv("NPU_DBG_PRE")) : 0;
    static const long dbg_post = getenv("NPU_DBG_POST") ? atol(getenv("NPU_DBG_POST")) : 0;
    static const bool dbg_refence = getenv("NPU_DBG_REFENCE") != nullptr, dbg_status = getenv("NPU_DBG_STATUS") != nullptr;
    for (volatile long i = 0; i < dbg_pre; i = i + 1) {}
    npu_exec(descs_, n_);
    err = fence();
    if (dbg_status) {
      uint64_t st = npu_status();
      if (st & 0xffffffffffffull) fprintf(stderr, "npu: status 0x%llx after fence (%zu descriptors)\n", (unsigned long long)st, n_);
    }
    if (dbg_refence) err |= npu_fence();
    for (volatile long i = 0; i < dbg_post; i = i + 1) {}
  }
  n_ = 0;
  for (void *p : scratch_) free64(p);
  scratch_.clear();
  for (float *b : kblocks_) free64(b);
  kblocks_.clear();
  kused_ = 0;
  if (err) throw Error("npu: descriptor error status " + std::to_string(err));
}

}  // namespace npurt
