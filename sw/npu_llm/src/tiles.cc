// Tensor parallelism across NPU tiles: graph splitting and the tile team (see tiles.h).
#include "tiles.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "npu_host.h"
#include "npu_rocc.h"
#include "npu_runtime.h"

#if !defined(NPU_BAREMETAL)
#include <thread>
#if defined(__riscv) && defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#endif

namespace nl {

// ------------------------------------------------------- P-register mirror --
namespace {
uint64_t g_pval[NPU_NUM_PREGS];
uint64_t g_pver[NPU_NUM_PREGS];  // version of each register's last CPU write
std::atomic<uint64_t> g_pclock{0};
}  // namespace

void psetr(unsigned idx, uint64_t v) {
  idx %= NPU_NUM_PREGS;
  npu_setr(idx, v);
  g_pval[idx] = v;
  g_pver[idx] = ++g_pclock;
}

// ------------------------------------------------------------- splitting ----
namespace {

bool ind(const npu_desc_t &d, int i) { return (d.s[1] >> i) & 1u; }
unsigned bits(unsigned dt) { return npu_dtype_bits(dt); }

constexpr uint64_t kMinSplitBytes = 32 << 10;  // weight bytes below which a column split is not worth a barrier

struct Adj {
  int slot;
  int64_t off;
};

// apply address offsets to a copy of d for one tile; indirect address slots get in-stream ADDR fix-ups on
// their P-register before and after.  false if two indirect slots share a register with different offsets.
bool place(const npu_desc_t &d, const std::vector<Adj> &adj, std::vector<npu_desc_t> &out) {
  npu_desc_t x = d;
  std::vector<std::pair<unsigned, int64_t>> fix;
  for (auto &a : adj) {
    if (ind(d, a.slot)) {  // every indirect address slot, also unshifted ones that may share the register
      unsigned r = d.s[a.slot] % NPU_NUM_PREGS;
      bool dup = false;
      for (auto &f : fix)
        if (f.first == r) {
          if (f.second != a.off) return false;
          dup = true;
        }
      if (!dup) fix.push_back({r, a.off});
    } else if (a.off && npu_desc_addr(&d, (unsigned)a.slot)) {
      npu_desc_set_addr(&x, (unsigned)a.slot, npu_desc_addr(&d, (unsigned)a.slot) + (uint64_t)a.off);
    }
  }
  for (auto &f : fix)
    if (f.second) { npu_desc_t r; npu_d_reg(&r, NPU_OP_ADDR, f.first, (uint64_t)f.second); out.push_back(r); }
  out.push_back(x);
  for (auto &f : fix)
    if (f.second) { npu_desc_t r; npu_d_reg(&r, NPU_OP_ADDR, f.first, (uint64_t)-f.second); out.push_back(r); }
  return true;
}

// split a GEMM over T tiles: by output columns (NK weights), else by batch.  Returns 0 (not split), 1 (columns), 2 (batch).
// M, N, K may come from P-registers (e.g. the KV length) for a batch split, which leaves them unchanged.
int split_gemm(const npu_desc_t &d, int T, std::vector<std::vector<npu_desc_t>> &tiles) {
  for (int i : {5, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30, 31})
    if (ind(d, i)) return 0;
  const bool dyn = ind(d, 2) || ind(d, 3) || ind(d, 4);
  const unsigned x = NPU_D_X(d.s[0]), fl = NPU_D_FLAGS(d.s[0]);
  const unsigned dtB = (x >> 4) & 15, dtC = (x >> 8) & 15, dtS = (x >> 12) & 15;
  const int64_t N = d.s[3], K = d.s[4], batch = d.s[5] ? d.s[5] : 1, bdiv = d.s[30] ? d.s[30] : 1;
  const int64_t bsB = d.s[22];
  if (bits(dtC) % 8 || !bits(dtB)) return 0;
  const uint64_t wbytes = (uint64_t)N * K * bits(dtB) / 8 * (bsB ? (batch + bdiv - 1) / bdiv : 1);
  std::vector<std::vector<npu_desc_t>> out(T);
  const bool vecab = fl & (NPU_GF_ALPHA_VEC | NPU_GF_BETA_VEC);
  if (!dyn && !(fl & NPU_GF_B_KN) && wbytes >= kMinSplitBytes && N >= 32 * T) {
    const int64_t per = ((N + T - 1) / T + 31) / 32 * 32;
    for (int h = 0; h < T; h++) {
      int64_t n0 = h * per, n = std::min<int64_t>(per, N - n0);
      if (n <= 0) continue;
      npu_desc_t y = d;
      y.s[3] = (uint32_t)n;
      std::vector<Adj> adj = {{6, 0}, {8, 0}, {10, n0 * (int64_t)d.s[17]},
                              {12, (fl & NPU_GF_SB_ROW) ? n0 * (int64_t)bits(dtS) / 8 : n0 * (int64_t)d.s[20]},
                              {14, n0 * (int64_t)bits(dtC) / 8}, {26, vecab ? 0 : n0 * 4}};
      if (!place(y, adj, out[h])) return 0;
    }
    tiles.swap(out);
    return 1;
  }
  if (batch >= T) {
    const int64_t groups = (batch + bdiv - 1) / bdiv, pg = (groups + T - 1) / T;
    const int64_t sstride = d.s[31] ? d.s[31] : 4;
    for (int h = 0; h < T; h++) {
      int64_t b0 = h * pg * bdiv, nb = std::min<int64_t>(pg * bdiv, batch - b0);
      if (nb <= 0) continue;
      npu_desc_t y = d;
      y.s[5] = (uint32_t)nb;
      std::vector<Adj> adj = {{6, b0 * (int64_t)d.s[21]}, {10, b0 / bdiv * bsB}, {14, b0 * (int64_t)d.s[23]},
                              {8, b0 * (int64_t)d.s[24]}, {12, b0 / bdiv * (int64_t)d.s[25]}, {26, vecab ? b0 * sstride : 0}};
      if (!place(y, adj, out[h])) return 0;
    }
    tiles.swap(out);
    return 2;
  }
  return 0;
}

// split a VEC op over T tiles by rows (or batches) when its microprogram never reads the row / batch index
// (operand selectors 21 / 23), so every row computes the same thing wherever it starts.
constexpr uint64_t kMinSplitElems = 16 << 10;

bool prog_row_local(const npu_desc_t &d) {
  const uint64_t *u = (const uint64_t *)(uintptr_t)npu_desc_addr(&d, 30);
  if (!u) return false;
  for (int i = 0; i < NPU_UPROG_MAX; i++) {
    uint64_t w = u[i];
    for (int sh : {13, 18, 23}) {
      unsigned sel = (unsigned)(w >> sh) & 31u;
      if (sel == 21 || sel == 23) return false;
    }
    if ((w & 0xff) == NPU_U_END && (w >> 8) == 0) break;  // padding after the program
  }
  return true;
}

// rows / cols may come from P-registers for a batch split (unknown size: split whenever batch >= T).
int split_vec(const npu_desc_t &d, int T, std::vector<std::vector<npu_desc_t>> &tiles) {
  for (int i : {5, 14, 15, 16, 17, 25, 26, 27, 28, 30, 31})
    if (ind(d, i)) return 0;
  const bool dyn = ind(d, 2) || ind(d, 3);
  const int64_t rows = d.s[2], cols = d.s[3], batch = d.s[5] ? d.s[5] : 1;
  if ((!dyn && (uint64_t)rows * cols * batch < kMinSplitElems) || !prog_row_local(d)) return 0;
  std::vector<std::vector<npu_desc_t>> out(T);
  const bool by_rows = !dyn && (rows >= 2 * T || batch < T);
  const int64_t n = by_rows ? rows : batch;
  if (n < T) return 0;
  const int64_t per = (n + T - 1) / T;
  for (int h = 0; h < T; h++) {
    int64_t i0 = h * per, k = std::min<int64_t>(per, n - i0);
    if (k <= 0) continue;
    npu_desc_t y = d;
    y.s[by_rows ? 2 : 5] = (uint32_t)k;
    std::vector<Adj> adj;
    if (by_rows) adj = {{6, i0 * (int64_t)d.s[14]}, {8, i0 * (int64_t)d.s[15]}, {10, i0 * (int64_t)d.s[16]}, {12, i0 * (int64_t)d.s[17]}};
    else adj = {{6, i0 * (int64_t)d.s[25]}, {8, i0 * (int64_t)d.s[26]}, {10, i0 * (int64_t)d.s[27]}, {12, i0 * (int64_t)d.s[28]}};
    if (!place(y, adj, out[h])) return 0;
  }
  tiles.swap(out);
  return by_rows ? 3 : 4;
}

}  // namespace

std::vector<std::vector<npu_desc_t>> split_tiles(const std::vector<npu_desc_t> &d, int T, volatile uint64_t *flags,
                                                 TileSplitStats *st) {
  std::vector<std::vector<npu_desc_t>> t(T);
  TileSplitStats s;
  static const bool vec_split = !getenv("NL_TILES_NO_VEC");
  // debugging: NL_TILES_KINDS bit mask of the split kinds used (1 columns, 2 batch, 4 VEC), NL_TILES_MAX: split
  // at most that many descriptors per graph
  static const int kinds = getenv("NL_TILES_KINDS") ? atoi(getenv("NL_TILES_KINDS")) : 7;
  static const int max_split = getenv("NL_TILES_MAX") ? atoi(getenv("NL_TILES_MAX")) : 1 << 30;
  enum { NONE, T0, SPLIT } last = NONE;
  auto flag = [&](int h) { return (const volatile void *)(flags + 8 * h); };
  auto barrier = [&](int kind) {  // 0 join, 1 fork, 2 full
    s.barriers++;
    for (int h = 0; h < T; h++) {
      auto &o = t[h];
      npu_desc_t r;
      npu_d_reg(&r, NPU_OP_ADDR, kEpochReg, 1);
      o.push_back(r);
      bool pub = kind == 2 || (kind == 0 ? h != 0 : h == 0);
      if (pub) { npu_d_reg(&r, NPU_OP_STORER, kEpochReg, (uint64_t)(uintptr_t)flag(h)); o.push_back(r); }
      for (int j = 0; j < T; j++) {
        if (j == h) continue;
        bool wait = kind == 2 || (kind == 0 ? h == 0 : j == 0);
        if (wait) { npu_d_waitr(&r, kEpochReg, flag(j), 16, 0); o.push_back(r); }
      }
    }
  };
  for (const npu_desc_t &x : d) {
    unsigned op = NPU_D_OPCODE(x.s[0]);
    if (op == NPU_OP_NOP || op == NPU_OP_BARRIER) continue;
    if (op == NPU_OP_SETR || op == NPU_OP_ADDR || op == NPU_OP_LOADR) {
      for (auto &o : t) o.push_back(x);
      continue;
    }
    std::vector<std::vector<npu_desc_t>> parts;
    int how = op == NPU_OP_GEMM ? split_gemm(x, T, parts) : op == NPU_OP_VEC && vec_split ? split_vec(x, T, parts) : 0;
    s.how.push_back(0);
    if (how && (!(kinds & (how == 1 ? 1 : how == 2 ? 2 : 4)) || s.split_n + s.split_batch + s.split_vec >= max_split)) how = 0;
    if (how) {
      if (last != NONE) barrier(last == T0 ? 1 : 2);
      for (int h = 0; h < T; h++) t[h].insert(t[h].end(), parts[h].begin(), parts[h].end());
      last = SPLIT;
      (how == 1 ? s.split_n : how == 2 ? s.split_batch : s.split_vec)++;
      s.how.back() = how;
    } else {
      if (last == SPLIT) barrier(0);
      t[0].push_back(x);
      last = T0;
      s.tile0++;
    }
  }
  if (st) *st = s;
  return t;
}

// ------------------------------------------------------------------ team ----
namespace {

struct Team {
  int T = 1;
  volatile uint64_t *flags = nullptr;
  const npu_desc_t *const *buf = nullptr;
  const size_t *n = nullptr;
  std::atomic<uint64_t> gen{0};
  std::atomic<int> done{0};
  std::atomic<uint64_t> err{0};
};
Team g_team;
#if defined(NPU_BAREMETAL)
std::atomic<Team *> g_published{nullptr};
#endif

inline void relax() {
#if defined(NPU_BAREMETAL)
  asm volatile("nop");
#elif defined(__riscv) || defined(__x86_64__) || defined(__aarch64__)
  std::this_thread::yield();
#endif
}

void worker_loop(Team &tm, int h) {
  uint64_t seen_gen = 0, seen_p = 0;
  // the tile starts from the CPU's view of the P-registers
  npu_setr(kEpochReg, 0);
  for (;;) {
    uint64_t g;
    while ((g = tm.gen.load(std::memory_order_acquire)) == seen_gen) relax();
    seen_gen = g;
    uint64_t pc = g_pclock.load(std::memory_order_acquire);
    for (int i = 0; i < NPU_NUM_PREGS; i++)
      if (g_pver[i] > seen_p && i != kEpochReg) npu_setr((unsigned)i, g_pval[i]);
    seen_p = pc;
    uint64_t e = 0;
    if (tm.n[h]) {
      npu_exec(tm.buf[h], tm.n[h]);
      e = npu_fence();
    }
    if (e) tm.err.fetch_or(e);
    tm.done.fetch_add(1, std::memory_order_acq_rel);
  }
}

}  // namespace

int tiles() { return g_team.T; }
volatile uint64_t *tile_flags() { return g_team.flags; }

void set_tiles(int T) {
  if (T < 1 || T > kMaxTiles) throw std::runtime_error("tiles: 1.." + std::to_string(kMaxTiles));
  if (g_team.T > 1 || T == 1) { if (T != g_team.T && g_team.T > 1) throw std::runtime_error("tiles: already set"); return; }
  Team &tm = g_team;
  tm.T = T;
  tm.flags = (volatile uint64_t *)npurt::alloc64((size_t)T * 64);
  for (int i = 0; i < T * 8; i++) tm.flags[i] = 0;
  npu_setr(kEpochReg, 0);
#if defined(NPU_BAREMETAL)
  g_published.store(&tm, std::memory_order_release);  // harts 1..T-1 are spinning in nl_tile_worker
#else
#if defined(__riscv) && defined(__linux__)
  cpu_set_t cs;
  CPU_ZERO(&cs);
  CPU_SET(0, &cs);
  sched_setaffinity(0, sizeof(cs), &cs);  // tile 0 = hart 0 (P-registers live in that hart's NPU)
#endif
  for (int h = 1; h < T; h++) {
    std::thread([h] {
#if defined(__riscv) && defined(__linux__)
      cpu_set_t c;
      CPU_ZERO(&c);
      CPU_SET(h, &c);
      pthread_setaffinity_np(pthread_self(), sizeof(c), &c);
#endif
      npu_host_set_tile((unsigned)h);
      worker_loop(g_team, h);
    }).detach();
  }
#endif
}

uint64_t tiles_run(const npu_desc_t *const *buf, const size_t *n) {
  Team &tm = g_team;
  npurt::pin_process();
  tm.buf = buf;
  tm.n = n;
  tm.err.store(0);
  tm.done.store(0, std::memory_order_release);
  tm.gen.fetch_add(1, std::memory_order_acq_rel);
  uint64_t e = 0;
  if (n[0]) {
    npu_exec(buf[0], n[0]);
    e = npu_fence();
  }
  while (tm.done.load(std::memory_order_acquire) != tm.T - 1) relax();
  return e | tm.err.load();
}

}  // namespace nl

extern "C" void nl_tile_worker(int hart) {
#if defined(NPU_BAREMETAL)
  asm volatile("csrs mstatus, %0" ::"r"(3ul << 15));  // mstatus.XS: this hart's NPU
  nl::Team *tm;
  while (!(tm = nl::g_published.load(std::memory_order_acquire))) asm volatile("nop");
  if (hart >= tm->T) for (;;) asm volatile("wfi");
  nl::worker_loop(*tm, hart);
#else
  (void)hart;
#endif
}
