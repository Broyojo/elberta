// Unit testbench for one NPU engine (VxuEngine / GemmEngine / CopyEngine).
//
// Emulates the engine's DMA ports against a sparse byte memory with a
// configurable latency, a shared bandwidth budget (64-byte beats per cycle)
// and random back-pressure, feeds descriptors from a test file produced by
// npu/rtl/unit/gen_tests.py (which ran the same descriptors on the functional
// model), and compares the resulting memory bit-exactly.
//
//   ./tb <testfile> [+lat=N] [+bw=beats_per_cycle] [+stall=pct] [+trace] [+seed=N]
#include <verilated.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include TOP_HEADER
#ifdef TB_TRACE
#include <verilated_vcd_c.h>
static VerilatedVcdC *tfp = nullptr;
static bool tracing = false;
#endif

#ifndef NRD
#error "define NRD (read ports)"
#endif
#ifndef NWR
#error "define NWR (write ports)"
#endif

static TB_TOP *top;
static uint64_t cyc = 0;

// ------------------------------------------------------------------ memory --
struct Memory {
  std::unordered_map<uint64_t, std::vector<uint8_t>> pages;  // 4 KB pages
  uint8_t *page(uint64_t a) {
    auto &p = pages[a >> 12];
    if (p.empty()) p.assign(4096, 0);
    return p.data();
  }
  uint8_t rd(uint64_t a) { return page(a)[a & 4095]; }
  void wr(uint64_t a, uint8_t v) { page(a)[a & 4095] = v; }
} mem;

// --------------------------------------------------------- port accessors --
// Verilator exposes the ports as distinct members; map them to arrays.
struct RdPort {
  CData *req_valid, *req_ready, *resp_valid, *resp_ready, *resp_bytes, *resp_last;
  QData *req_addr;
  IData *req_bytes;
  VlWide<16> *resp_data;
};
struct WrPort {
  CData *req_valid, *req_ready, *data_valid, *data_ready;
  QData *req_addr;
  IData *req_bytes;
  VlWide<16> *data_data;
  CData *done;
};
#define RDP(i) {&top->io_rd_##i##_req_valid, &top->io_rd_##i##_req_ready, &top->io_rd_##i##_resp_valid, \
                &top->io_rd_##i##_resp_ready, &top->io_rd_##i##_resp_bits_bytes, &top->io_rd_##i##_resp_bits_last, \
                &top->io_rd_##i##_req_bits_addr, &top->io_rd_##i##_req_bits_bytes, &top->io_rd_##i##_resp_bits_data}
#define WRP(i) {&top->io_wr_##i##_req_valid, &top->io_wr_##i##_req_ready, &top->io_wr_##i##_data_valid, \
                &top->io_wr_##i##_data_ready, &top->io_wr_##i##_req_bits_addr, &top->io_wr_##i##_req_bits_bytes, \
                &top->io_wr_##i##_data_bits_data, &top->io_wr_##i##_done}
static std::vector<RdPort> rdp;
static IData *cmd_slots[32];
static std::vector<WrPort> wrp;
static void bind_ports() {
  IData *cs[32] = {&top->io_cmd_bits_s_0, &top->io_cmd_bits_s_1, &top->io_cmd_bits_s_2, &top->io_cmd_bits_s_3, &top->io_cmd_bits_s_4, &top->io_cmd_bits_s_5, &top->io_cmd_bits_s_6, &top->io_cmd_bits_s_7, &top->io_cmd_bits_s_8, &top->io_cmd_bits_s_9, &top->io_cmd_bits_s_10, &top->io_cmd_bits_s_11, &top->io_cmd_bits_s_12, &top->io_cmd_bits_s_13, &top->io_cmd_bits_s_14, &top->io_cmd_bits_s_15, &top->io_cmd_bits_s_16, &top->io_cmd_bits_s_17, &top->io_cmd_bits_s_18, &top->io_cmd_bits_s_19, &top->io_cmd_bits_s_20, &top->io_cmd_bits_s_21, &top->io_cmd_bits_s_22, &top->io_cmd_bits_s_23, &top->io_cmd_bits_s_24, &top->io_cmd_bits_s_25, &top->io_cmd_bits_s_26, &top->io_cmd_bits_s_27, &top->io_cmd_bits_s_28, &top->io_cmd_bits_s_29, &top->io_cmd_bits_s_30, &top->io_cmd_bits_s_31};
  memcpy(cmd_slots, cs, sizeof(cs));
  rdp = {RDP(0)
#if NRD > 1
         , RDP(1)
#endif
#if NRD > 2
         , RDP(2)
#endif
#if NRD > 3
         , RDP(3)
#endif
#if NRD > 4
         , RDP(4)
#endif
  };
  wrp = {WRP(0)
#if NWR > 1
         , WRP(1)
#endif
  };
}

// --------------------------------------------------------------- DMA model --
// Each port is decoupled by small FIFOs (as in the real DMA).  Bandwidth
// (64-byte beats per cycle, shared by all ports) is spent when a read beat is
// produced from memory and when a write beat is drained into memory.
struct RdReq { uint64_t addr, bytes, ready_at, produced; };
struct Beat { uint8_t d[64]; uint64_t n; bool last; uint64_t addr; };
struct RdState { std::deque<RdReq> q; std::deque<Beat> fifo; };
struct WrReq { uint64_t addr, bytes, beat; };
struct WrState { std::deque<WrReq> q; std::deque<Beat> fifo; };
static RdState rds[NRD];
static WrState wrs[NWR];
static int LAT = 40, STALL = 0, DEPTH = 16;  // DEPTH: requests in flight per port
static double BW = 1.0;
static double bw_credit = 0;
static std::mt19937_64 rng(1);
static uint64_t bytes_rd = 0, bytes_wr = 0;
static bool stall_now[NRD + NWR];

static void produce_and_drain() {
  // round-robin-ish: reads first then writes, one beat per port per cycle max
  for (int p = 0; p < NRD; p++) {
    auto &st = rds[p];
    if (st.q.empty() || st.fifo.size() >= 4 || bw_credit < 1.0) continue;
    RdReq &r = st.q.front();
    if (r.ready_at > cyc) continue;
    Beat bt;
    uint64_t off = r.produced * 64;
    bt.n = std::min<uint64_t>(64, r.bytes - off);
    memset(bt.d, 0, 64);
    for (uint64_t i = 0; i < bt.n; i++) bt.d[i] = mem.rd(r.addr + off + i);
    bt.last = off + bt.n >= r.bytes;
    st.fifo.push_back(bt);
    bw_credit -= 1.0;
    r.produced++;
    if (bt.last) st.q.pop_front();
  }
  for (int p = 0; p < NWR; p++) {
    auto &st = wrs[p];
    if (st.fifo.empty() || bw_credit < 1.0) continue;
    Beat &bt = st.fifo.front();
    for (uint64_t i = 0; i < bt.n; i++) mem.wr(bt.addr + i, bt.d[i]);
    bytes_wr += bt.n;
    bw_credit -= 1.0;
    st.fifo.pop_front();
  }
}

static void drive() {
  for (int p = 0; p < NRD + NWR; p++) stall_now[p] = STALL > 0 && (int)(rng() % 100) < STALL;
  for (int p = 0; p < NRD; p++) {
    RdPort &P = rdp[p];
    size_t outstanding = rds[p].q.size();
    *P.req_ready = (int)outstanding < DEPTH;
    bool can = !rds[p].fifo.empty() && !stall_now[p];
    *P.resp_valid = can;
    if (can) {
      Beat &bt = rds[p].fifo.front();
      for (int i = 0; i < 16; i++) { uint32_t v; memcpy(&v, bt.d + 4 * i, 4); (*P.resp_data)[i] = v; }
      *P.resp_bytes = (CData)bt.n;
      *P.resp_last = bt.last;
    }
  }
  for (int p = 0; p < NWR; p++) {
    WrPort &P = wrp[p];
    *P.req_ready = (int)wrs[p].q.size() < DEPTH;
    *P.data_ready = !wrs[p].q.empty() && wrs[p].fifo.size() < 4 && !stall_now[NRD + p];
    *P.done = wrs[p].q.empty() && wrs[p].fifo.empty();  // all accepted beats are in memory
  }
}

static void sample() {
  for (int p = 0; p < NRD; p++) {
    RdPort &P = rdp[p];
    auto &st = rds[p];
    if (*P.resp_valid && *P.resp_ready) { bytes_rd += st.fifo.front().n; st.fifo.pop_front(); }
    if (*P.req_valid && *P.req_ready) {
      if (*P.req_bytes == 0) { fprintf(stderr, "cycle %lu: rd port %d zero-length request\n", cyc, p); exit(3); }
      st.q.push_back({*P.req_addr, *P.req_bytes, cyc + LAT, 0});
    }
  }
  for (int p = 0; p < NWR; p++) {
    WrPort &P = wrp[p];
    auto &st = wrs[p];
    if (*P.data_valid && *P.data_ready) {
      WrReq &r = st.q.front();
      Beat bt;
      uint64_t off = r.beat * 64;
      bt.n = std::min<uint64_t>(64, r.bytes - off);
      bt.addr = r.addr + off;
      for (int i = 0; i < 16; i++) { uint32_t v = (*P.data_data)[i]; memcpy(bt.d + 4 * i, &v, 4); }
      st.fifo.push_back(bt);
      r.beat++;
      if (off + bt.n >= r.bytes) st.q.pop_front();
    }
    if (*P.req_valid && *P.req_ready) {
      if (*P.req_bytes == 0) { fprintf(stderr, "cycle %lu: wr port %d zero-length request\n", cyc, p); exit(3); }
      st.q.push_back({*P.req_addr, *P.req_bytes, 0});
    }
  }
}

static uint64_t tsim = 0;
static void tick() {
  produce_and_drain();
  drive();
  top->clock = 0;
  top->eval();
#ifdef TB_TRACE
  if (tracing) tfp->dump(tsim);
#endif
  tsim += 500;
  sample();
  top->clock = 1;
  top->eval();
#ifdef TB_TRACE
  if (tracing) tfp->dump(tsim);
#endif
  tsim += 500;
  cyc++;
  bw_credit = std::min(bw_credit + BW, BW + 1.0);
}

// --------------------------------------------------------------- testfile --
struct Seg { uint64_t addr; std::vector<uint8_t> data; };
struct Case {
  std::string name;
  std::vector<Seg> inputs, expect;
  std::vector<std::vector<uint32_t>> descs;
};

static std::vector<Case> load(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(2); }
  std::vector<Case> cases;
  uint32_t tag;
  while (fread(&tag, 4, 1, f) == 1) {
    if (tag == 1) {  // new case: name
      uint32_t n; fread(&n, 4, 1, f);
      std::string s(n, ' '); fread(&s[0], 1, n, f);
      cases.push_back({s, {}, {}, {}});
    } else if (tag == 2 || tag == 4) {  // input / expected segment
      uint64_t a, n; fread(&a, 8, 1, f); fread(&n, 8, 1, f);
      Seg s{a, std::vector<uint8_t>(n)};
      fread(s.data.data(), 1, n, f);
      (tag == 2 ? cases.back().inputs : cases.back().expect).push_back(std::move(s));
    } else if (tag == 3) {  // descriptor (32 x u32)
      std::vector<uint32_t> d(32);
      fread(d.data(), 4, 32, f);
      cases.back().descs.push_back(d);
    } else { fprintf(stderr, "bad tag %u\n", tag); exit(2); }
  }
  fclose(f);
  return cases;
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  const char *tf = nullptr;
  bool trace = false;
  std::string vcdfile, vcdcase;
  uint64_t max_cycles = 200000000;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("+lat=", 0) == 0) LAT = atoi(a.c_str() + 5);
    else if (a.rfind("+bw=", 0) == 0) BW = atof(a.c_str() + 4);
    else if (a.rfind("+stall=", 0) == 0) STALL = atoi(a.c_str() + 7);
    else if (a.rfind("+depth=", 0) == 0) DEPTH = atoi(a.c_str() + 7);
    else if (a.rfind("+seed=", 0) == 0) rng.seed(atoll(a.c_str() + 6));
    else if (a.rfind("+max=", 0) == 0) max_cycles = atoll(a.c_str() + 5);
    else if (a == "+trace") trace = true;
    else if (a.rfind("+vcd=", 0) == 0) vcdfile = a.substr(5);
    else if (a.rfind("+vcdcase=", 0) == 0) vcdcase = a.substr(9);
    else if (a[0] != '+') tf = argv[i];
  }
  if (!tf) { fprintf(stderr, "usage: tb testfile [+lat=N] [+bw=X] [+stall=P]\n"); return 2; }
  top = new TB_TOP;
  bind_ports();
#ifdef TB_TRACE
  if (!vcdfile.empty()) {
    Verilated::traceEverOn(true);
    tfp = new VerilatedVcdC;
    top->trace(tfp, 99);
    tfp->open(vcdfile.c_str());
  }
#endif
  top->reset = 1;
  for (int i = 0; i < 5; i++) tick();
  top->reset = 0;
  auto cases = load(tf);
  int fails = 0;
  for (auto &c : cases) {
    for (auto &s : c.inputs) for (size_t i = 0; i < s.data.size(); i++) mem.wr(s.addr + i, s.data[i]);
#ifdef TB_TRACE
    tracing = tfp && (vcdcase.empty() || c.name == vcdcase);
#endif
    uint64_t c0 = cyc, rd0 = bytes_rd, wr0 = bytes_wr, mac0 = top->io_macs, ve0 = top->io_vecElems;
    bool err = false;
    for (auto &d : c.descs) {
      for (int i = 0; i < 32; i++) *cmd_slots[i] = d[i];
      top->io_cmd_valid = 1;
      while (true) {
        produce_and_drain(); drive(); top->clock = 0; top->eval();
        bool fire = top->io_cmd_ready;
        sample(); top->clock = 1; top->eval(); cyc++;
        bw_credit = std::min(bw_credit + BW, BW + 1.0);
        if (fire) break;
        if (cyc > max_cycles) { fprintf(stderr, "timeout waiting for cmd ready\n"); return 4; }
      }
      top->io_cmd_valid = 0;
      while (!top->io_done) {
        tick();
        if (cyc - c0 > max_cycles) { fprintf(stderr, "%s: TIMEOUT after %lu cycles\n", c.name.c_str(), cyc - c0); return 4; }
      }
      err |= top->io_error;
      tick();
    }
    // all outstanding writes must have landed
    for (int i = 0; i < 2000; i++) {
      bool idle = true;
      for (int p = 0; p < NWR; p++) idle &= wrs[p].q.empty() && wrs[p].fifo.empty();
      if (idle) break;
      tick();
    }
    size_t bad = 0, total = 0;
    uint64_t first_bad = 0;
    for (auto &s : c.expect) {
      for (size_t i = 0; i < s.data.size(); i++) {
        total++;
        if (mem.rd(s.addr + i) != s.data[i]) { if (!bad) first_bad = s.addr + i; bad++; }
      }
    }
    uint64_t cycles = cyc - c0;
    printf("%-36s %s cycles=%-9lu rdB=%-9lu wrB=%-9lu macs=%-10lu vec=%-9lu%s\n", c.name.c_str(),
           bad ? "FAIL" : "ok  ", cycles, bytes_rd - rd0, bytes_wr - wr0, (unsigned long)(top->io_macs - mac0),
           (unsigned long)(top->io_vecElems - ve0), err ? " ENGINE-ERROR" : "");
    if (bad) {
      printf("    %zu/%zu bytes differ, first at %#lx\n", bad, total, first_bad);
      for (auto &s : c.expect) {
        if (first_bad >= s.addr && first_bad < s.addr + s.data.size()) {
          uint64_t o = (first_bad - s.addr) & ~15ull;
          printf("    expect @%#lx:", s.addr + o);
          for (int i = 0; i < 16 && o + i < s.data.size(); i++) printf(" %02x", s.data[o + i]);
          printf("\n    got    @%#lx:", s.addr + o);
          for (int i = 0; i < 16 && o + i < s.data.size(); i++) printf(" %02x", mem.rd(s.addr + o + i));
          printf("\n");
        }
      }
      fails++;
    }
    if (err) fails++;
    (void)trace;
  }
  printf("%s: %d/%zu cases failed\n", fails ? "FAILED" : "PASSED", fails, cases.size());
#ifdef TB_TRACE
  if (tfp) tfp->close();
#endif
  delete top;
  return fails ? 1 : 0;
}
