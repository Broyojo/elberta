#include "graph.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if !defined(NPU_BAREMETAL)
#include <fnmatch.h>
#endif
#include <mutex>
#include <stdexcept>

#include "npu_rocc.h"
#include "npu_runtime.h"
#include "npu_ucode_lib.h"
#include "tiles.h"
#if !defined(__riscv)
#include "npusim.h"
#endif

namespace nl {

// ----------------------------------------------------------------- arena ----
Arena::~Arena() {
  for (auto &b : blks_) npurt::free64(b.p);
}

void *Arena::alloc(size_t bytes, size_t align) {
  if (align < 64) align = 64;
  bytes = (bytes + 63) & ~(size_t)63;
  if (bytes == 0) bytes = 64;
  // 4 MB chunks, zeroed per allocation: only memory that is used gets touched (and, once the process is
  // pinned for the NPU, locked); a 64 MB chunk cleared up front cost ~50 MB of resident memory per process
  const size_t chunk = 4ull << 20;
  if (bytes >= chunk / 2) {  // big allocations get their own block
    auto *p = static_cast<uint8_t *>(npurt::alloc64(bytes));
    memset(p, 0, bytes);
    blks_.insert(blks_.begin(), Blk{p, bytes, bytes});
    used_ += bytes;
    return p;
  }
  for (auto &b : blks_) {
    size_t off = (b.off + align - 1) / align * align;
    if (off + bytes <= b.cap) {
      b.off = off + bytes;
      used_ += bytes;
      memset(b.p + off, 0, bytes);
      return b.p + off;
    }
  }
  auto *p = static_cast<uint8_t *>(npurt::alloc64(chunk));
  memset(p, 0, bytes);
  blks_.push_back(Blk{p, chunk, bytes});
  used_ += bytes;
  return p;
}

// -------------------------------------------------------------- graph -------
Graph::~Graph() {
  if (buf_) npurt::free64(buf_);
  for (auto *p : tbuf_) npurt::free64(p);
}

void Graph::label(const std::string &l, int layer) {
  auto it = label_ids_.find(l);
  if (it == label_ids_.end()) {
    uint16_t id = (uint16_t)labels_.size();
    labels_.push_back(l);
    it = label_ids_.emplace(l, id).first;
  }
  cur_label_ = it->second;
  cur_layer_ = layer;
}

npu_desc_t &Graph::add() {
  if (labels_.empty()) label("op");
  d_.emplace_back();
  memset(&d_.back(), 0, sizeof(npu_desc_t));
  lab_.push_back(cur_label_);
  lay_.push_back((int16_t)cur_layer_);
  return d_.back();
}

static void check32(int64_t v, const char *what) {
  if (v < 0 || v > (int64_t)UINT32_MAX) throw std::runtime_error(std::string("descriptor field out of range: ") + what);
}
static void checks32(int64_t v, const char *what) {
  if (v < INT32_MIN || v > INT32_MAX) throw std::runtime_error(std::string("descriptor stride out of range: ") + what);
}

void Graph::gemm1(const GemmOp &g) {
  check32(g.M, "M"); check32(g.N, "N"); check32(g.K, "K"); check32(g.lda, "lda"); check32(g.ldb, "ldb");
  check32(g.ldc, "ldc"); check32(g.bsA, "bsA"); check32(g.bsB, "bsB"); check32(g.bsC, "bsC");
  npu_gemm_args_t a;
  memset(&a, 0, sizeof a);
  a.M = (unsigned)g.M; a.N = (unsigned)g.N; a.K = (unsigned)g.K; a.batch = (unsigned)g.batch;
  a.A = g.A; a.SA = g.SA; a.B = g.B; a.SB = g.SB; a.C = g.C; a.bias = g.svec ? g.svec : g.bias;
  a.sstride = (uint32_t)g.sstride;
  a.dtA = g.dtA; a.dtB = g.dtB; a.dtC = g.dtC; a.dtS = g.dtS; a.flags = g.flags;
  a.lda = (uint32_t)g.lda; a.ldb = (uint32_t)g.ldb; a.ldc = (uint32_t)g.ldc;
  a.ldsa = (uint32_t)g.ldsa; a.ldsb = (uint32_t)g.ldsb;
  a.bsA = (uint32_t)g.bsA; a.bsB = (uint32_t)g.bsB; a.bsC = (uint32_t)g.bsC;
  a.bsSA = (uint32_t)g.bsSA; a.bsSB = (uint32_t)g.bsSB;
  a.bdiv = (uint32_t)g.bdiv; a.alpha = g.alpha; a.beta = g.beta;
  npu_desc_t &d = add();
  npu_d_gemm(&d, &a);
  d.s[28] = npu_f2u(g.alpha);
  for (auto &i : g.ind) npu_d_indirect(&d, (unsigned)i.slot, (unsigned)i.preg);
}

// An NPU without NPU_CAPS_KSPLIT takes one A row of at most npurt::abuf_bytes() (NpuParams.abufBytes) per
// descriptor, so there a longer reduction becomes K chunks of whole scale blocks, as the NPUs with the bit split it
// themselves: the first applies beta (and its vector) and the bias, later ones add onto C (ACCUM, beta 1).  C
// must be fp32 then.  Operands addressed through P-registers advance with in-stream ADDR descriptors and are
// restored after the last chunk.  A K that comes from a P-register (attention over the KV length) cannot be split
// here: such NPUs limit the context to the A buffer.
void Graph::gemm(const GemmOp &g) {
  static const bool hw = (npurt::caps() & NPU_CAPS_KSPLIT) && !getenv("NPU_ABUF_BYTES");
  static const int64_t abuf = npurt::abuf_bytes();
  const int64_t ebA = npu_dtype_bits((unsigned)g.dtA) / 8;
  const int64_t kc = ebA ? abuf / ebA / NPU_QBLK * NPU_QBLK : 0;
  if (hw || kc <= 0 || g.K <= kc) return gemm1(g);
  if (g.dtC != NPU_DT_F32)
    throw std::runtime_error("GEMM K=" + std::to_string(g.K) + " exceeds the NPU A buffer (" + std::to_string(abuf) +
                             " B) and C is not fp32");
  const int64_t ebB = npu_dtype_bits((unsigned)g.dtB);  // bits: INT4 B
  const int64_t sb = npu_dtype_bits((unsigned)(g.dtS == NPU_DT_NONE ? NPU_DT_F16 : g.dtS)) / 8;
  // byte offset of K element k in each K-indexed operand (slot of its address)
  auto koff = [&](int slot, int64_t k) -> int64_t {
    switch (slot) {
    case 6: return k * ebA;
    case 8: return (g.flags & NPU_GF_SA_ROW) ? 0 : k / NPU_QBLK * sb;
    case 10: return (g.flags & NPU_GF_B_KN) ? k * g.ldb : k * ebB / 8;
    case 12: return (g.flags & NPU_GF_SB_ROW) ? 0 : k / NPU_QBLK * sb;
    default: return 0;
    }
  };
  std::map<int, int64_t> pmove;  // P-register -> bytes per K element moved so far (indirect K-indexed operands)
  std::map<int, int> pslot;
  for (auto &i : g.ind)
    if (i.slot == 6 || i.slot == 8 || i.slot == 10 || i.slot == 12) {
      if (pslot.count(i.preg)) throw std::runtime_error("K-split GEMM: P-register shared by two operands");
      pslot[i.preg] = i.slot;
    }
  auto ptr = [](const void *p, int64_t off) { return p ? static_cast<const void *>(static_cast<const char *>(p) + off) : p; };
  int64_t moved = 0;  // K offset the P-registers currently carry
  for (int64_t k0 = 0; k0 < g.K; k0 += kc) {
    GemmOp p = g;
    p.K = std::min(kc, g.K - k0);
    p.A = ptr(g.A, koff(6, k0)); p.SA = ptr(g.SA, koff(8, k0));
    p.B = ptr(g.B, koff(10, k0)); p.SB = ptr(g.SB, koff(12, k0));
    for (auto &ps : pslot)
      if (k0 != moved) addr(ps.first, koff(ps.second, k0) - koff(ps.second, moved));
    moved = k0;
    if (k0) {
      p.flags = (g.flags | NPU_GF_ACCUM) & ~(unsigned)NPU_GF_BETA_VEC;
      p.beta = 1.f;
      p.bias = nullptr;
      if (!(p.flags & NPU_GF_ALPHA_VEC)) p.svec = nullptr;
    }
    gemm1(p);
  }
  for (auto &ps : pslot)
    if (moved) addr(ps.first, -koff(ps.second, moved));
}

void Graph::vec(const VecOp &v) {
  const uint64_t *prog = npurt::uprog(v.fn);
  if (!prog) throw std::runtime_error("unknown VEC program " + std::to_string(v.fn));
  for (int64_t s : {v.rs0, v.rs1, v.rs2, v.rsD, v.cs0, v.cs1, v.cs2, v.csD}) checks32(s, "vec stride");
  for (int64_t s : {v.bs0, v.bs1, v.bs2, v.bsD, v.rows, v.cols, v.batch}) check32(s, "vec size/batch stride");
  npu_vec_args_t a;
  memset(&a, 0, sizeof a);
  a.fn = v.fn; a.rows = (unsigned)v.rows; a.cols = (unsigned)v.cols; a.batch = (unsigned)v.batch;
  a.src0 = v.s0; a.src1 = v.s1; a.src2 = v.s2; a.dst = v.d; a.prog = prog;
  a.dt0 = v.dt0; a.dt1 = v.dt1; a.dt2 = v.dt2; a.dtD = v.dtD;
  a.rs0 = (int32_t)v.rs0; a.rs1 = (int32_t)v.rs1; a.rs2 = (int32_t)v.rs2; a.rsD = (int32_t)v.rsD;
  a.cs0 = (int32_t)v.cs0; a.cs1 = (int32_t)v.cs1; a.cs2 = (int32_t)v.cs2; a.csD = (int32_t)v.csD;
  a.bs0 = (uint32_t)v.bs0; a.bs1 = (uint32_t)v.bs1; a.bs2 = (uint32_t)v.bs2; a.bsD = (uint32_t)v.bsD;
  a.imm0 = v.imm0; a.imm1 = v.imm1; a.imm2 = v.imm2; a.imm3 = v.imm3;
  npu_desc_t &d = add();
  npu_d_vec(&d, &a);
  for (auto &i : v.ind) npu_d_indirect(&d, (unsigned)i.slot, (unsigned)i.preg);
}

void Graph::copy2d(int64_t rows, int64_t row_bytes, const void *src, void *dst, int64_t src_rs, int64_t dst_rs,
                   std::vector<Ind> ind) {
  check32(rows, "rows"); check32(row_bytes, "row_bytes"); check32(src_rs, "src_rs"); check32(dst_rs, "dst_rs");
  npu_desc_t &d = add();
  npu_d_copy2d(&d, (uint64_t)rows, (uint64_t)row_bytes, src, dst, (uint32_t)src_rs, (uint32_t)dst_rs);
  for (auto &i : ind) npu_d_indirect(&d, (unsigned)i.slot, (unsigned)i.preg);
}

void Graph::gather(int64_t count, int64_t row_bytes, const void *src, const int32_t *idx, void *dst, int64_t src_rs,
                   int64_t dst_rs) {
  check32(count, "count"); check32(row_bytes, "row_bytes");
  npu_desc_t &d = add();
  npu_d_gather(&d, (uint64_t)count, (uint64_t)row_bytes, src, idx, NPU_DT_I32, dst, (uint32_t)src_rs, (uint32_t)dst_rs);
}

void Graph::addr(int preg, int64_t delta) {
  npu_desc_t &d = add();
  npu_d_reg(&d, NPU_OP_ADDR, (unsigned)preg, (uint64_t)delta);
}

void Graph::setr(int preg, uint64_t value) {
  npu_desc_t &d = add();
  npu_d_reg(&d, NPU_OP_SETR, (unsigned)preg, value);
}

void Graph::loadr(int preg, const void *addr) {
  npu_desc_t &d = add();
  npu_d_reg(&d, NPU_OP_LOADR, (unsigned)preg, (uint64_t)(uintptr_t)addr);
}

void Graph::finalize() {
  if (buf_) npurt::free64(buf_);
  int esplit = 0;
  // NL_HWPROF counts per input descriptor: whole VEC ops on one engine
  const int E = getenv("NL_HWPROF") ? 1 : vxu_engines();
  std::vector<npu_desc_t> whole = tiles() > 1 ? d_ : split_engines(d_, E, &esplit);
  bufn_ = whole.size();
  buf_ = static_cast<npu_desc_t *>(npurt::alloc64(std::max<size_t>(1, whole.size()) * sizeof(npu_desc_t)));
  memcpy(buf_, whole.data(), whole.size() * sizeof(npu_desc_t));
  for (auto *p : tbuf_) npurt::free64(p);
  tbuf_.clear();
  tn_.clear();
  if (tiles() > 1) {
    TileSplitStats st;
    auto parts = split_tiles(d_, tiles(), tile_flags(), &st);
    for (auto &t : parts) {
      int n = 0;
      const std::vector<npu_desc_t> v = split_engines(t, E, &n);
      esplit += n;
      auto *p = static_cast<npu_desc_t *>(npurt::alloc64(std::max<size_t>(1, v.size()) * sizeof(npu_desc_t)));
      if (!v.empty()) memcpy(p, v.data(), v.size() * sizeof(npu_desc_t));
      tbuf_.push_back(p);
      tn_.push_back(v.size());
    }
    if (getenv("NL_TILES_VERBOSE"))
      fprintf(stderr, "tiles: %s: %zu descs -> %d column-split + %d batch-split GEMMs, %d split VEC, %d on tile 0, %d barriers\n",
              name_.c_str(), d_.size(), st.split_n, st.split_batch, st.split_vec, st.tile0, st.barriers);
    if (getenv("NL_TILES_VERBOSE") && atoi(getenv("NL_TILES_VERBOSE")) > 1) {
      size_t k = 0;
      for (size_t i = 0; i < d_.size(); i++) {
        unsigned op = NPU_D_OPCODE(d_[i].s[0]);
        if (op == NPU_OP_NOP || op == NPU_OP_BARRIER || op == NPU_OP_SETR || op == NPU_OP_ADDR || op == NPU_OP_LOADR) continue;
        if (k < st.how.size() && st.how[k])
          fprintf(stderr, "  split %d: #%zu %s L%d  s2..5 %u %u %u %u flags %x\n", st.how[k], i, labels_[lab_[i]].c_str(),
                  lay_[i], d_[i].s[2], d_[i].s[3], d_[i].s[4], d_[i].s[5], NPU_D_FLAGS(d_[i].s[0]));
        k++;
      }
    }
  }
  if (getenv("NL_TILES_VERBOSE"))
    fprintf(stderr, "engines: %s: %zu descs, %d VEC ops over %d engines\n", name_.c_str(), d_.size(), esplit, E);
}

// ------------------------------------------------------ hardware profile ----
// NL_HWPROF=<file>: graphs run one descriptor per npu.exec with the NPU performance counters read around each, and
// the per-(graph, descriptor) totals go to <file> (CSV) at exit.  Order and results are unchanged; what is lost is
// the overlap of a descriptor's fetch with the previous one's tail (a few hundred cycles per descriptor).
// NL_HWPROF_GRAPHS=<pattern>[,<pattern>...] (fnmatch, e.g. "step_B1_T1_m*") profiles only the graphs it names and
// runs the others whole (a long prompt's prefill chunks at full speed, then a profiled decode).
namespace {
struct ProfRow {
  std::string label;
  int layer = -1;
  uint32_t s0 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
  uint64_t calls = 0;
  npurt::Perf sum;
};
struct HwProf {
  std::string path;
  std::map<std::pair<std::string, size_t>, ProfRow> rows;
  ~HwProf() { dump(); }
  void dump() const {
    FILE *f = fopen(path.c_str(), "w");
    if (!f) return;
    fprintf(f, "graph,idx,layer,label,opcode,flags,x,s2,s3,s4,s5,calls,busy,bytes_rd,bytes_wr,macs,fmacs,vec_elems,descs,tlb\n");
    for (auto &kv : rows) {
      const ProfRow &r = kv.second;
      fprintf(f, "%s,%zu,%d,%s,%u,%u,%u,%u,%u,%u,%u,%llu", kv.first.first.c_str(), kv.first.second, r.layer,
              r.label.c_str(), NPU_D_OPCODE(r.s0), NPU_D_FLAGS(r.s0), NPU_D_X(r.s0), r.s2, r.s3, r.s4, r.s5,
              (unsigned long long)r.calls);
      for (int k = 0; k < NPU_PERF_NUM; k++) fprintf(f, ",%llu", (unsigned long long)r.sum.v[k]);
      fprintf(f, "\n");
    }
    fclose(f);
  }
};
HwProf *hwprof() {
  static HwProf *p = getenv("NL_HWPROF") ? new HwProf{getenv("NL_HWPROF"), {}} : nullptr;
  static struct Dump { ~Dump() { delete p; } } dump;  // written at exit
  return p;
}
bool hwprof_selects(const std::string &graph) {
#if defined(NPU_BAREMETAL)
  (void)graph;
  return true;
#else
  static const char *pat = getenv("NL_HWPROF_GRAPHS");
  if (!pat || !*pat) return true;
  std::string all(pat);
  for (size_t b = 0; b <= all.size();) {
    size_t e = all.find(',', b);
    if (e == std::string::npos) e = all.size();
    if (e > b && fnmatch(all.substr(b, e - b).c_str(), graph.c_str(), 0) == 0) return true;
    b = e + 1;
  }
  return false;
#endif
}
}  // namespace

void hwprof_dump() {
  if (HwProf *p = hwprof()) p->dump();
}

void Graph::run() {
  if (!buf_) finalize();
  if (!tbuf_.empty()) {
    uint64_t e = tiles_run(tbuf_.data(), tn_.data());
    if (e) throw std::runtime_error("NPU error status " + std::to_string(e) + " in graph " + name_ + " (tiles)");
    return;
  }
  npurt::pin_process();
  HwProf *hp = hwprof();
  if (hp && hwprof_selects(name_)) {
    npurt::Perf a = npurt::perf_read();
    for (size_t i = 0; i < d_.size(); i++) {
      npu_exec(buf_ + i, 1);
      uint64_t e = npurt::fence();
      if (e) throw std::runtime_error("NPU error status " + std::to_string(e) + " in graph " + name_ + " (profiled)");
      npurt::Perf b = npurt::perf_read();
      ProfRow &r = hp->rows[{name_, i}];
      if (!r.calls) {
        r.label = labels_[lab_[i]];
        std::replace(r.label.begin(), r.label.end(), ',', ';');  // CSV field
        r.layer = lay_[i];
        r.s0 = d_[i].s[0]; r.s2 = d_[i].s[2]; r.s3 = d_[i].s[3]; r.s4 = d_[i].s[4]; r.s5 = d_[i].s[5];
      }
      r.calls++;
      npurt::Perf dlt = b - a;
      for (int k = 0; k < NPU_PERF_NUM; k++) r.sum.v[k] += dlt.v[k];
      a = b;
    }
    return;
  }
  npu_exec(buf_, bufn_);
  uint64_t e = npurt::fence();
  if (e) throw std::runtime_error("NPU error status " + std::to_string(e) + " in graph " + name_);
}

// ------------------------------------------------------------ tracing -------
const char *vec_fn_name(unsigned fn) {
  for (unsigned i = 0; i < NPU_UPROG_TABLE_LEN; i++)
    if (npu_uprog_table[i].fn == fn) return npu_uprog_table[i].name;
  return "?";
}

static const char *opname(uint32_t op) {
  switch (op) {
  case NPU_OP_GEMM: return "GEMM";
  case NPU_OP_VEC: return "VEC";
  case NPU_OP_GATHER: return "GATHER";
  case NPU_OP_COPY2D: return "COPY2D";
  case NPU_OP_ADDR: return "ADDR";
  case NPU_OP_SETR: return "SETR";
  case NPU_OP_LOADR: return "LOADR";
  case NPU_OP_STORER: return "STORER";
  case NPU_OP_BARRIER: return "BARRIER";
  default: return "NOP";
  }
}

static const char *dtname(uint32_t dt) {
  switch (dt) {
  case NPU_DT_F32: return "f32";
  case NPU_DT_BF16: return "bf16";
  case NPU_DT_F16: return "f16";
  case NPU_DT_I8: return "i8";
  case NPU_DT_I4: return "i4";
  case NPU_DT_I32: return "i32";
  default: return "-";
  }
}

Json RunTrace::totals() const {
  uint64_t n = d.size(), brd = 0, bwr = 0, urd = 0, uwr = 0, macs = 0, fmacs = 0, lane = 0;
  uint64_t gemm_n = 0, vec_n = 0, mov_n = 0, reg_n = 0, w_rd = 0;
  for (auto &x : d) {
    brd += x.bytes_rd; bwr += x.bytes_wr; urd += x.uniq_rd; uwr += x.uniq_wr;
    macs += x.macs; fmacs += x.fmacs; lane += x.lane_ops;
    if (x.opcode == NPU_OP_GEMM) gemm_n++;
    else if (x.opcode == NPU_OP_VEC) vec_n++;
    else if (x.opcode == NPU_OP_COPY2D || x.opcode == NPU_OP_GATHER) mov_n++;
    else reg_n++;
  }
  (void)w_rd;
  Json t = Json::object();
  t.set("descriptors", Json(n));
  t.set("gemm", Json(gemm_n)); t.set("vec", Json(vec_n)); t.set("move", Json(mov_n)); t.set("reg", Json(reg_n));
  t.set("int_macs", Json(macs)); t.set("fp_macs", Json(fmacs)); t.set("vxu_lane_ops", Json(lane));
  t.set("stream_bytes_rd", Json(brd)); t.set("stream_bytes_wr", Json(bwr));
  t.set("dram_bytes_rd", Json(urd)); t.set("dram_bytes_wr", Json(uwr));
  t.set("dram_bytes", Json(urd + uwr));
  t.set("desc_fetch_bytes", Json(n * (uint64_t)NPU_DESC_BYTES));
  return t;
}

Json RunTrace::to_json(bool per_desc) const {
  Json j = Json::object();
  j.set("graph", graph);
  if (!tag.empty()) j.set("tag", tag);
  for (auto &kv : meta.o) j.set(kv.first, kv.second);
  j.set("totals", totals());
  // per-label aggregation
  std::map<std::string, std::array<uint64_t, 6>> agg;
  for (size_t i = 0; i < d.size(); i++) {
    std::string l = g ? g->desc_label(i) : "op";
    // strip the layer index prefix "L12." for the aggregate
    auto &a = agg[l];
    a[0]++; a[1] += d[i].uniq_rd + d[i].uniq_wr; a[2] += d[i].macs; a[3] += d[i].fmacs; a[4] += d[i].lane_ops;
    a[5] += d[i].bytes_rd + d[i].bytes_wr;
  }
  Json by = Json::object();
  for (auto &kv : agg) {
    Json e = Json::object();
    e.set("n", Json(kv.second[0])); e.set("dram_bytes", Json(kv.second[1])); e.set("int_macs", Json(kv.second[2]));
    e.set("fp_macs", Json(kv.second[3])); e.set("vxu_lane_ops", Json(kv.second[4])); e.set("stream_bytes", Json(kv.second[5]));
    by.set(kv.first, e);
  }
  j.set("by_label", by);
  // per layer (layer -1 = embedding / head, -2 = MTP), and per label within the layer
  std::map<int, std::map<std::string, std::array<uint64_t, 6>>> lay;
  for (size_t i = 0; i < d.size(); i++) {
    int l = g ? g->desc_layer(i) : -1;
    auto &a = lay[l][g ? g->desc_label(i) : "op"];
    a[0]++; a[1] += d[i].uniq_rd + d[i].uniq_wr; a[2] += d[i].macs; a[3] += d[i].fmacs; a[4] += d[i].lane_ops;
    a[5] += d[i].opcode == NPU_OP_GEMM;
  }
  Json bl = Json::array();
  for (auto &kv : lay) {
    Json e = Json::object(), ops = Json::object();
    uint64_t n = 0, by = 0, im = 0, fm = 0, lo = 0, ng = 0;
    for (auto &op : kv.second) {
      Json o = Json::object();
      o.set("n", Json(op.second[0])); o.set("gemm", Json(op.second[5])); o.set("dram_bytes", Json(op.second[1]));
      o.set("int_macs", Json(op.second[2])); o.set("fp_macs", Json(op.second[3])); o.set("vxu_lane_ops", Json(op.second[4]));
      ops.set(op.first, o);
      n += op.second[0]; by += op.second[1]; im += op.second[2]; fm += op.second[3]; lo += op.second[4]; ng += op.second[5];
    }
    e.set("layer", Json(kv.first));
    e.set("descriptors", Json(n)); e.set("gemm", Json(ng)); e.set("dram_bytes", Json(by));
    e.set("int_macs", Json(im)); e.set("fp_macs", Json(fm)); e.set("vxu_lane_ops", Json(lo));
    e.set("ops", ops);
    bl.push(e);
  }
  j.set("by_layer", bl);
  if (per_desc) {
    Json arr = Json::array();
    for (size_t i = 0; i < d.size(); i++) {
      const DescTrace &x = d[i];
      Json e = Json::object();
      e.set("i", Json((uint64_t)i));
      e.set("op", opname(x.opcode));
      if (g) { e.set("label", g->desc_label(i)); e.set("layer", Json(g->desc_layer(i))); }
      if (x.opcode == NPU_OP_VEC) e.set("fn", vec_fn_name(x.fn));
      if (x.opcode == NPU_OP_GEMM) {
        e.set("M", Json(x.M)); e.set("N", Json(x.N)); e.set("K", Json(x.K)); e.set("batch", Json(x.batch));
        e.set("dtA", dtname(x.dtA)); e.set("dtB", dtname(x.dtB)); e.set("dtC", dtname(x.dtC));
        if (x.macs) e.set("int_macs", Json(x.macs));
        if (x.fmacs) e.set("fp_macs", Json(x.fmacs));
      } else if (x.opcode == NPU_OP_VEC) {
        e.set("rows", Json(x.M)); e.set("cols", Json(x.N)); e.set("batch", Json(x.batch));
        e.set("lane_ops", Json(x.lane_ops));
      } else if (x.opcode == NPU_OP_COPY2D || x.opcode == NPU_OP_GATHER) {
        e.set("rows", Json(x.M)); e.set("row_bytes", Json(x.N));
      }
      e.set("rd", Json(x.uniq_rd)); e.set("wr", Json(x.uniq_wr));
      e.set("stream_rd", Json(x.bytes_rd)); e.set("stream_wr", Json(x.bytes_wr));
      arr.push(e);
    }
    j.set("descriptors", arr);
  }
  return j;
}

#if !defined(__riscv)
namespace {
// Memory map that records the (64B-line) footprint of every access.
struct TrackMem : npu::Mem {
  struct Buf { std::vector<std::pair<uint64_t, uint64_t>> rd, wr; };
  std::mutex mu;
  std::vector<Buf *> bufs;
  uint64_t ex_lo = 0, ex_hi = 0;  // excluded range (microprogram table)
  Buf *mine() {
    static thread_local std::map<const TrackMem *, Buf *> tl;
    auto it = tl.find(this);
    if (it != tl.end()) return it->second;
    std::lock_guard<std::mutex> g(mu);
    Buf *b = new Buf();
    bufs.push_back(b);
    tl[this] = b;
    return b;
  }
  static void push(std::vector<std::pair<uint64_t, uint64_t>> &v, uint64_t a, uint64_t n) {
    if (!v.empty() && v.back().second == a) v.back().second = a + n;
    else v.emplace_back(a, a + n);
  }
  uint8_t *ptr(uint64_t va, size_t n, bool write) override {
    if (!(va >= ex_lo && va < ex_hi)) {
      Buf *b = mine();
      push(write ? b->wr : b->rd, va, n);
    }
    return reinterpret_cast<uint8_t *>(va);
  }
  static uint64_t lines(std::vector<std::pair<uint64_t, uint64_t>> &v) {
    for (auto &p : v) { p.first &= ~63ull; p.second = (p.second + 63) & ~63ull; }
    std::sort(v.begin(), v.end());
    uint64_t tot = 0, cs = 0, ce = 0;
    bool open = false;
    for (auto &p : v) {
      if (open && p.first <= ce) { ce = std::max(ce, p.second); continue; }
      if (open) tot += ce - cs;
      cs = p.first; ce = p.second; open = true;
    }
    if (open) tot += ce - cs;
    return tot;
  }
  void collect(uint64_t &rd, uint64_t &wr) {
    std::vector<std::pair<uint64_t, uint64_t>> R, W;
    for (Buf *b : bufs) {
      R.insert(R.end(), b->rd.begin(), b->rd.end()); b->rd.clear();
      W.insert(W.end(), b->wr.begin(), b->wr.end()); b->wr.clear();
    }
    rd = lines(R);
    wr = lines(W);
  }
};
}  // namespace

bool trace_supported() { return true; }

void run_traced(Graph &g, RunTrace &out) {
  static TrackMem *mem = nullptr;
  static npu::Sim *sim = nullptr;
  if (!sim) {
    mem = new TrackMem();
    const uint64_t *p0 = npurt::uprog(npu_uprog_table[0].fn);
    mem->ex_lo = (uint64_t)(uintptr_t)p0;
    mem->ex_hi = mem->ex_lo + (uint64_t)NPU_UPROG_TABLE_LEN * NPU_UPROG_MAX * 8;
    sim = new npu::Sim(mem);
  }
  const char *th = getenv("NPU_THREADS");
  sim->threads = th ? atoi(th) : 0;
  for (int i = 0; i < NPU_NUM_PREGS; i++) sim->preg[i] = npu_getr((unsigned)i);
  sim->error = 0;
  out.graph = g.name();
  out.g = &g;
  out.d.clear();
  out.d.reserve(g.size());
  npu::DescStats last;
  sim->trace = [&](const npu_desc_t &, const npu::DescStats &st) { last = st; };
  for (size_t i = 0; i < g.size(); i++) {
    sim->exec(g.descs()[i]);
    DescTrace t;
    t.opcode = last.opcode; t.fn = last.fn; t.M = last.M; t.N = last.N; t.K = last.K; t.batch = last.batch;
    t.bytes_rd = last.bytes_rd; t.bytes_wr = last.bytes_wr; t.macs = last.macs; t.fmacs = last.fmacs;
    t.lane_ops = last.vec_elems; t.dtA = last.dtA; t.dtB = last.dtB; t.dtC = last.dtC;
    mem->collect(t.uniq_rd, t.uniq_wr);
    out.d.push_back(t);
  }
  sim->trace = nullptr;
  for (int i = 0; i < NPU_NUM_PREGS; i++) psetr((unsigned)i, sim->preg[i]);  // mirrored to the other tiles
  if (sim->error) throw std::runtime_error("NPU error in traced graph " + g.name());
}
#else
bool trace_supported() { return false; }
void run_traced(Graph &g, RunTrace &out) {
  // no functional model on the target: run normally, record only the graph
  g.run();
  out.graph = g.name();
  out.g = &g;
  out.d.assign(g.size(), DescTrace{});
}
#endif

}  // namespace nl
