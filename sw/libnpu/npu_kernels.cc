#include "npu_kernels.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "npu_desc.h"

namespace npuk {

// ------------------------------------------------------------------ TV ----
unsigned dt_bytes(int dt) {
  switch (dt) {
  case NPU_DT_F32: case NPU_DT_I32: return 4;
  case NPU_DT_BF16: case NPU_DT_F16: return 2;
  case NPU_DT_I8: case NPU_DT_U8: case NPU_DT_I4: return 1;
  case NPU_DT_I64: return 8;
  default: return 0;
  }
}

int64_t TV::numel() const {
  int64_t n = 1;
  for (int i = 0; i < nd; i++) n *= sz[i];
  return n;
}

bool TV::contiguous() const {
  int64_t e = 1;
  for (int i = nd - 1; i >= 0; i--) {
    if (sz[i] != 1 && st[i] != e) return false;
    e *= sz[i];
  }
  return true;
}

TV tv(void *p, int dt, int nd, const int64_t *sz, const int64_t *st) {
  TV t;
  t.p = p; t.dt = dt; t.es = (int)dt_bytes(dt); t.nd = nd;
  for (int i = 0; i < nd; i++) { t.sz[i] = sz[i]; t.st[i] = st[i]; }
  return t;
}

TV tv_contig(void *p, int dt, int nd, const int64_t *sz) {
  TV t;
  t.p = p; t.dt = dt; t.es = (int)dt_bytes(dt); t.nd = nd;
  int64_t e = 1;
  for (int i = nd - 1; i >= 0; i--) { t.sz[i] = sz[i]; t.st[i] = e; e *= sz[i]; }
  return t;
}

TV tv_contig(void *p, int dt, std::initializer_list<int64_t> sizes) {
  int64_t s[MAXD];
  int n = 0;
  for (int64_t v : sizes) s[n++] = v;
  return tv_contig(p, dt, n, s);
}

TV tv_scalar(const void *p, int dt, const TV &shape) {
  TV t;
  t.p = const_cast<void *>(p); t.dt = dt; t.es = (int)dt_bytes(dt); t.nd = shape.nd;
  for (int i = 0; i < shape.nd; i++) { t.sz[i] = shape.sz[i]; t.st[i] = 0; }
  return t;
}

TV tv_permute(const TV &t, const int *perm) {
  TV r = t;
  for (int i = 0; i < t.nd; i++) { r.sz[i] = t.sz[perm[i]]; r.st[i] = t.st[perm[i]]; }
  return r;
}

// ------------------------------------------------------------- planning ---
namespace {
constexpr int MAXOP = 4;

struct Dim {
  int64_t n = 1;
  int64_t st[MAXOP] = {};
};

// the RTL VXU streams a row at column stride 1 or broadcasts one element (0); other strides are rejected
// (NPU_ERR_ENGINE, npu_isa.h), so plans move another dim to the columns, run one element per row, or stage
inline bool cs_ok(int64_t cs) { return cs == 0 || cs == 1; }

inline bool fits_i32(int64_t v) { return v >= INT32_MIN && v <= INT32_MAX; }
inline bool fits_u32(int64_t v) { return v >= 0 && v <= (int64_t)UINT32_MAX; }

bool vec_dt_ok(int dt) {
  switch (dt) {
  case NPU_DT_F32: case NPU_DT_BF16: case NPU_DT_F16: case NPU_DT_I8: case NPU_DT_U8: case NPU_DT_I32: case NPU_DT_I64:
    return true;
  default: return false;
  }
}

// Drop size-1 dims, order by the strides of operand 0 (then 1, ...) descending
// and merge adjacent dims that are contiguous with respect to every operand.
std::vector<Dim> collapse(const std::vector<Dim> &in, int nop) {
  std::vector<Dim> v;
  for (const Dim &d : in)
    if (d.n != 1) v.push_back(d);
  std::stable_sort(v.begin(), v.end(), [&](const Dim &a, const Dim &b) {
    for (int k = 0; k < nop; k++) {
      int64_t x = a.st[k] < 0 ? -a.st[k] : a.st[k], y = b.st[k] < 0 ? -b.st[k] : b.st[k];
      if (x != y) return x > y;
    }
    return false;
  });
  std::vector<Dim> out;
  for (const Dim &d : v) {
    if (!out.empty()) {
      Dim &p = out.back();
      bool ok = true;
      for (int k = 0; k < nop; k++)
        if (p.st[k] != d.st[k] * d.n) { ok = false; break; }
      if (ok) {
        p.n *= d.n;
        for (int k = 0; k < nop; k++) p.st[k] = d.st[k];
        continue;
      }
    }
    out.push_back(d);
  }
  return out;
}

struct Plan {
  int64_t cols = 1, rows = 1, batch = 1;
  int64_t cs[MAXOP] = {}, rs[MAXOP] = {}, bs[MAXOP] = {};  // element strides
  std::vector<Dim> loops;                                  // outer -> inner
};

// assign collapsed dims (outer->inner) to [loops..., batch, rows] (+cols when with_cols)
Plan assign(const std::vector<Dim> &dims, bool with_cols) {
  Plan P;
  int n = (int)dims.size();
  int i = n - 1;
  if (with_cols && i >= 0) {
    P.cols = dims[i].n;
    for (int k = 0; k < MAXOP; k++) P.cs[k] = dims[i].st[k];
    i--;
  }
  if (i >= 0) {
    P.rows = dims[i].n;
    for (int k = 0; k < MAXOP; k++) P.rs[k] = dims[i].st[k];
    i--;
  }
  if (i >= 0) {
    P.batch = dims[i].n;
    for (int k = 0; k < MAXOP; k++) P.bs[k] = dims[i].st[k];
    i--;
  }
  for (int j = 0; j <= i; j++) P.loops.push_back(dims[j]);
  return P;
}

template <class F>
bool for_loops(const std::vector<Dim> &L, F f) {
  int64_t total = 1;
  for (const Dim &d : L) total *= d.n;
  std::vector<int64_t> idx(L.size(), 0);
  for (int64_t it = 0; it < total; it++) {
    int64_t off[MAXOP] = {};
    for (size_t i = 0; i < L.size(); i++)
      for (int k = 0; k < MAXOP; k++) off[k] += idx[i] * L[i].st[k];
    if (!f(off)) return false;
    for (int i = (int)L.size() - 1; i >= 0; i--) {
      if (++idx[i] < L[i].n) break;
      idx[i] = 0;
    }
  }
  return true;
}

struct VS {  // one VEC stream: rs, bs in bytes, cs in elements
  const void *p = nullptr;
  int dt = NPU_DT_F32;
  int64_t rs = 0, cs = 0, bs = 0;
};

bool vec_desc(Cmd &c, unsigned fn, int64_t rows, int64_t cols, int64_t batch, const VS &s0, const VS &s1, const VS &d,
              const VS &s2, const float imm[4]) {
  const uint64_t *prog = npurt::uprog(fn);
  if (!prog) return false;
  if (!fits_u32(rows) || !fits_u32(cols) || !fits_u32(batch)) return false;
  for (const VS *s : {&s0, &s1, &d, &s2})
    if (!fits_i32(s->rs) || !fits_i32(s->cs) || !fits_u32(s->bs)) return false;
  npu_vec_args_t a;
  memset(&a, 0, sizeof(a));
  a.fn = fn; a.rows = (unsigned)rows; a.cols = (unsigned)cols; a.batch = (unsigned)batch;
  a.src0 = s0.p; a.src1 = s1.p; a.src2 = s2.p; a.dst = const_cast<void *>(d.p); a.prog = prog;
  a.dt0 = s0.dt; a.dt1 = s1.dt; a.dt2 = s2.dt; a.dtD = d.dt;
  a.rs0 = (int32_t)s0.rs; a.rs1 = (int32_t)s1.rs; a.rsD = (int32_t)d.rs; a.rs2 = (int32_t)s2.rs;
  a.cs0 = (int32_t)s0.cs; a.cs1 = (int32_t)s1.cs; a.csD = (int32_t)d.cs; a.cs2 = (int32_t)s2.cs;
  a.bs0 = (uint32_t)s0.bs; a.bs1 = (uint32_t)s1.bs; a.bsD = (uint32_t)d.bs; a.bs2 = (uint32_t)s2.bs;
  a.imm0 = imm[0]; a.imm1 = imm[1]; a.imm2 = imm[2]; a.imm3 = imm[3];
  npu_d_vec(&c.add(), &a);
  return true;
}

bool copy2d_desc(Cmd &c, int64_t rows, int64_t row_bytes, const void *src, void *dst, int64_t srs, int64_t drs) {
  if (rows == 0 || row_bytes == 0) return true;
  if (!fits_u32(rows) || !fits_u32(row_bytes)) return false;
  if (rows == 1) srs = drs = 0;
  if (!fits_u32(srs) || !fits_u32(drs)) return false;
  npu_d_copy2d(&c.add(), (uint64_t)rows, (uint64_t)row_bytes, src, dst, (uint32_t)srs, (uint32_t)drs);
  return true;
}

inline char *bp(const void *p, int64_t off_elems, int es) {
  return const_cast<char *>(static_cast<const char *>(p)) + off_elems * es;
}

// Emit a VEC program over a plan.  ops: dst, s0, s1, s2 (any may be null except dst)
bool emit_plan(Cmd &c, unsigned fn, const Plan &P, const TV *ops[MAXOP], const float imm[4]) {
  size_t mark = c.size();
  bool ok = for_loops(P.loops, [&](const int64_t *off) {
    VS v[MAXOP];
    for (int k = 0; k < MAXOP; k++) {
      if (!ops[k] || !ops[k]->p) continue;
      int es = ops[k]->es;
      v[k].p = bp(ops[k]->p, off[k], es);
      v[k].dt = ops[k]->dt;
      v[k].rs = P.rows > 1 ? P.rs[k] * es : 0;
      v[k].cs = P.cols > 1 ? P.cs[k] : 1;  // a single column: any stride reads the same element
      v[k].bs = P.batch > 1 ? P.bs[k] * es : 0;
    }
    return vec_desc(c, fn, P.rows, P.cols, P.batch, v[1], v[2], v[0], v[3], imm);
  });
  if (!ok) c.truncate(mark);
  return ok;
}

bool same_shape(const TV &a, const TV &b) {
  if (a.nd != b.nd) return false;
  for (int i = 0; i < a.nd; i++)
    if (a.sz[i] != b.sz[i]) return false;
  return true;
}

// Make a contiguous scratch copy of t (broadcast dims, stride 0, are kept
// broadcast and not materialised).
bool compact_copy(Cmd &c, const TV &t, TV *out) {
  TV src = t;
  int64_t csz[MAXD];
  for (int i = 0; i < t.nd; i++) {
    csz[i] = t.st[i] == 0 ? 1 : t.sz[i];
    src.sz[i] = csz[i];
  }
  int64_t n = 1;
  for (int i = 0; i < t.nd; i++) n *= csz[i];
  void *buf = c.scratch((size_t)std::max<int64_t>(n, 1) * t.es);
  TV dst = tv_contig(buf, t.dt, t.nd, csz);
  dst.es = t.es;
  if (!copy(c, dst, src)) return false;
  TV r = dst;
  for (int i = 0; i < t.nd; i++) {
    r.sz[i] = t.sz[i];
    if (t.st[i] == 0) r.st[i] = 0;
  }
  *out = r;
  return true;
}
}  // namespace

// ----------------------------------------------------------- elementwise --
bool elementwise(Cmd &c, unsigned fn, const TV &dst, const TV *s0, const TV *s1, const TV *s2, float imm0, float imm1,
                 float imm2, float imm3) {
  const TV *ops[MAXOP] = {&dst, s0, s1, s2};
  for (int k = 0; k < MAXOP; k++) {
    if (!ops[k]) continue;
    if (!vec_dt_ok(ops[k]->dt)) return false;
    if (k && !same_shape(*ops[k], dst)) return false;
  }
  if (dst.numel() == 0) return true;
  std::vector<Dim> dims(dst.nd);
  for (int i = 0; i < dst.nd; i++) {
    dims[i].n = dst.sz[i];
    for (int k = 0; k < MAXOP; k++) dims[i].st[k] = ops[k] ? ops[k]->st[i] : 0;
  }
  std::vector<Dim> cd = collapse(dims, MAXOP);
  // the innermost dim becomes the columns: elementwise ops may use any dim every operand streams at stride 0 or 1,
  // and without one (a transposing copy) run one element per row
  auto dim_ok = [&](const Dim &d) {
    for (int k = 0; k < MAXOP; k++)
      if (ops[k] && ops[k]->p && !cs_ok(d.st[k])) return false;
    return true;
  };
  if (!cd.empty() && !dim_ok(cd.back())) {
    auto it = std::find_if(cd.rbegin(), cd.rend(), dim_ok);
    if (it != cd.rend()) {
      Dim d = *it;
      cd.erase(std::next(it).base());
      cd.push_back(d);
    }
  }
  Plan P = assign(cd, cd.empty() || dim_ok(cd.back()));
  float imm[4] = {imm0, imm1, imm2, imm3};
  return emit_plan(c, fn, P, ops, imm);
}

// --------------------------------------------------------------- row ops --
static bool rowop_staged(Cmd &c, unsigned fn, int dim, const TV *ops[], const float imm[4]);

bool rowop(Cmd &c, unsigned fn, int dim, const TV &dst, const TV *s0, const TV *s1, const TV *s2, const float imm[4]) {
  const TV *ops[MAXOP] = {&dst, s0, s1, s2};
  for (int k = 0; k < MAXOP; k++) {
    if (!ops[k]) continue;
    if (!vec_dt_ok(ops[k]->dt)) return false;
    if (k && !same_shape(*ops[k], dst)) return false;
  }
  if (dim < 0 || dim >= dst.nd) return false;
  if (dst.sz[dim] == 0) return false;
  if (dst.numel() == 0) return true;
  std::vector<Dim> dims;
  for (int i = 0; i < dst.nd; i++) {
    if (i == dim) continue;
    Dim d;
    d.n = dst.sz[i];
    for (int k = 0; k < MAXOP; k++) d.st[k] = ops[k] ? ops[k]->st[i] : 0;
    dims.push_back(d);
  }
  Plan P = assign(collapse(dims, MAXOP), false);
  P.cols = dst.sz[dim];
  for (int k = 0; k < MAXOP; k++) P.cs[k] = ops[k] ? ops[k]->st[dim] : 0;
  bool staged = false;
  for (int k = 0; k < MAXOP; k++)
    if (P.cols > 1 && ops[k] && ops[k]->p && !cs_ok(P.cs[k])) staged = true;
  if (staged) return rowop_staged(c, fn, dim, ops, imm);
  return emit_plan(c, fn, P, ops, imm);
}

// rowop along a dim some operand does not stream at stride 0 or 1: with that dim moved last, such operands go
// through contiguous scratch copies (dst and the aux stream, which programs may write, are copied back)
static bool rowop_staged(Cmd &c, unsigned fn, int dim, const TV *ops[], const float imm[4]) {
  const TV &dst = *ops[0];
  int perm[MAXD], np = 0;
  for (int i = 0; i < dst.nd; i++)
    if (i != dim) perm[np++] = i;
  perm[np++] = dim;
  size_t mark = c.size();
  TV t[MAXOP];
  const TV *sp[MAXOP] = {};
  bool back[MAXOP] = {};
  for (int k = 0; k < MAXOP; k++) {
    if (!ops[k]) continue;
    t[k] = tv_permute(*ops[k], perm);
    sp[k] = &t[k];
    if (!ops[k]->p || cs_ok(ops[k]->st[dim])) continue;
    TV v = t[k];
    if (k == 0) {
      void *buf = c.scratch((size_t)v.numel() * v.es);
      t[k] = tv_contig(buf, v.dt, v.nd, v.sz);
      back[k] = true;
    } else {
      if (!compact_copy(c, v, &t[k])) { c.truncate(mark); return false; }
      back[k] = k == 3;
    }
  }
  if (!rowop(c, fn, dst.nd - 1, *sp[0], sp[1], sp[2], sp[3], imm)) { c.truncate(mark); return false; }
  for (int k = 0; k < MAXOP; k++)
    if (back[k] && !copy(c, tv_permute(*ops[k], perm), t[k])) { c.truncate(mark); return false; }
  return true;
}

bool reduce(Cmd &c, unsigned fn, const TV &dst0, const TV &src0, uint64_t mask, float imm0) {
  TV src = src0, dst = dst0;
  if (src.nd == 0) {  // scalar: reduce a 1-element dim
    src.nd = dst.nd = 1;
    src.sz[0] = dst.sz[0] = 1;
    src.st[0] = dst.st[0] = 0;
    mask = 1;
  }
  if (dst.nd != src.nd) return false;
  for (int i = 0; i < src.nd; i++)
    if (src.sz[i] == 0) return false;
  bool arg = fn == NPU_V_RARGMAX || fn == NPU_V_RARGMIN;
  std::vector<int> R;
  int any = -1;
  for (int i = 0; i < src.nd; i++) {
    if (!((mask >> i) & 1)) continue;
    if (any < 0) any = i;
    dst.sz[i] = src.sz[i];
    dst.st[i] = 0;
    if (src.sz[i] != 1) R.push_back(i);
  }
  if (any < 0) return false;
  float imm[4] = {imm0, 0.f, 0.f, 0.f};
  if (R.size() <= 1) return rowop(c, fn, R.empty() ? any : R[0], dst, &src, nullptr, nullptr, imm);

  // several reduced dims: coalesce them (original order, so a flattened
  // argmax index is the row-major index over the reduced dims)
  bool can = true;
  for (size_t j = 0; j + 1 < R.size(); j++)
    if (src.st[R[j]] != src.st[R[j + 1]] * src.sz[R[j + 1]]) can = false;
  TV s2 = src, d2 = dst;
  if (!can) {
    // permuted contiguous copy [kept..., reduced...]
    if (!vec_exact_dt(src.dt) && !arg) return false;
    int perm[MAXD], np = 0;
    for (int i = 0; i < src.nd; i++)
      if (!((mask >> i) & 1) || src.sz[i] == 1) perm[np++] = i;
    for (int r : R) perm[np++] = r;
    TV sp = tv_permute(src, perm);
    void *buf = c.scratch((size_t)sp.numel() * sp.es);
    TV tmp = tv_contig(buf, sp.dt, sp.nd, sp.sz);
    if (!copy(c, tmp, sp)) return false;
    s2 = tmp;
    d2 = tv_permute(dst, perm);
    // now reduced dims are the last |R| dims, contiguous
    std::vector<int> R2;
    for (int j = 0; j < (int)R.size(); j++) R2.push_back(sp.nd - (int)R.size() + j);
    R = R2;
  }
  TV s3, d3;
  s3.p = s2.p; s3.dt = s2.dt; s3.es = s2.es; s3.nd = 0;
  d3.p = d2.p; d3.dt = d2.dt; d3.es = d2.es; d3.nd = 0;
  int64_t n = 1;
  for (int i = 0; i < s2.nd; i++) {
    if (std::find(R.begin(), R.end(), i) != R.end()) { n *= s2.sz[i]; continue; }
    s3.sz[s3.nd] = s2.sz[i]; s3.st[s3.nd++] = s2.st[i];
    d3.sz[d3.nd] = d2.sz[i]; d3.st[d3.nd++] = d2.st[i];
  }
  s3.sz[s3.nd] = n; s3.st[s3.nd++] = s2.st[R.back()];
  d3.sz[d3.nd] = n; d3.st[d3.nd++] = 0;
  return rowop(c, fn, s3.nd - 1, d3, &s3, nullptr, nullptr, imm);
}

bool softmax(Cmd &c, const TV &dst, const TV &src, int dim, bool log) {
  float imm[4] = {1.f, 0.f, -1.f, 0.f};  // scale 1, no causal mask
  // NPU_V_SOFTMAX_NANROW: fully masked (all -inf) rows give NaN, as in PyTorch
  return rowop(c, log ? NPU_V_LOGSOFTMAX : NPU_V_SOFTMAX_NANROW, dim, dst, &src, nullptr, nullptr, imm);
}

namespace {
// broadcast a 1-D parameter vector [N] along the leading dims of `shape` (last dim N)
TV row_param(const TV &p, const TV &shape) {
  TV t = p;
  t.nd = shape.nd;
  for (int i = 0; i < shape.nd; i++) { t.sz[i] = shape.sz[i]; t.st[i] = 0; }
  t.st[shape.nd - 1] = p.nd ? p.st[p.nd - 1] : 0;
  return t;
}
TV keep_last(const TV &stat, const TV &shape) {  // [.., 1] keepdim stats viewed with stride 0 on the last dim
  TV t = stat;
  t.nd = shape.nd;
  for (int i = 0; i < shape.nd; i++) { t.sz[i] = shape.sz[i]; t.st[i] = i < stat.nd ? stat.st[i] : 0; }
  t.st[shape.nd - 1] = 0;
  return t;
}
}  // namespace

bool layer_norm(Cmd &c, const TV &dst, const TV &x, const TV *w, const TV *b, float eps, const TV *mean, const TV *rstd) {
  if (x.nd < 1) return false;
  int64_t N = x.sz[x.nd - 1];
  if (N == 0) return false;
  float imm[4] = {eps, 0.f, 0.f, 1.f / (float)N};
  size_t mark = c.size();
  TV wv = w ? row_param(*w, x) : tv_scalar(c.konst(1.f), NPU_DT_F32, x);
  TV bv;
  if (b) bv = row_param(*b, x);
  bool ok = rowop(c, NPU_V_LAYERNORM, x.nd - 1, dst, &x, &wv, b ? &bv : nullptr, imm);
  if (ok && (mean || rstd)) {
    if (!mean || !rstd) ok = false;
    else {
      TV mv = keep_last(*mean, x), rv = keep_last(*rstd, x);
      ok = rowop(c, NPU_V_LNSTATS, x.nd - 1, mv, &x, nullptr, &rv, imm);
    }
  }
  if (!ok) c.truncate(mark);
  return ok;
}

bool rms_norm(Cmd &c, const TV &dst, const TV &x, const TV *w, float eps, float w_offset) {
  if (x.nd < 1) return false;
  int64_t N = x.sz[x.nd - 1];
  if (N == 0) return false;
  float imm[4] = {eps, w_offset, 0.f, 1.f / (float)N};
  TV wv;
  if (w) wv = row_param(*w, x);
  return rowop(c, NPU_V_RMSNORM, x.nd - 1, dst, &x, w ? &wv : nullptr, nullptr, imm);
}

bool cumsum(Cmd &c, const TV &dst, const TV &src, int dim) {
  float imm[4] = {0.f, 0.f, 0.f, 0.f};
  return rowop(c, NPU_V_CUMSUM, dim, dst, &src, nullptr, nullptr, imm);
}

// ------------------------------------------------------- data movement ----
static bool conv_ok(int s, int d) {
  if (is_float_dt(d)) return is_float_dt(s) || s == NPU_DT_I8 || s == NPU_DT_U8 || s == NPU_DT_I32 || s == NPU_DT_I64;
  if (d == NPU_DT_I32 || d == NPU_DT_I64) return is_float_dt(s) || s == NPU_DT_I8 || s == NPU_DT_U8;
  return false;
}

bool copy(Cmd &c, const TV &dst, const TV &src) {
  if (!same_shape(dst, src)) return false;
  if (dst.numel() == 0) return true;
  if (dst.dt != src.dt || dst.es != src.es) {
    if (!conv_ok(src.dt, dst.dt)) return false;
    return elementwise(c, NPU_V_COPY, dst, &src);
  }
  const int es = dst.es;
  if (es <= 0) return false;
  std::vector<Dim> dims(dst.nd);
  for (int i = 0; i < dst.nd; i++) {
    dims[i].n = dst.sz[i];
    dims[i].st[0] = dst.st[i];
    dims[i].st[1] = src.st[i];
  }
  std::vector<Dim> cd = collapse(dims, 2);
  if (cd.empty()) {
    Dim d;
    d.n = 1; d.st[0] = d.st[1] = 1;
    cd.push_back(d);
  }
  size_t mark = c.size();
  Dim in = cd.back();
  bool ok;
  if (in.st[0] == 1 && in.st[1] == 1) {
    // contiguous inner runs -> COPY2D rows
    Dim rows;
    std::vector<Dim> loops(cd.begin(), cd.end() - 1);
    if (!loops.empty()) { rows = loops.back(); loops.pop_back(); }
    ok = for_loops(loops, [&](const int64_t *off) {
      return copy2d_desc(c, rows.n, in.n * es, bp(src.p, off[1], es), bp(dst.p, off[0], es), rows.st[1] * es,
                         rows.st[0] * es);
    });
  } else if (vec_exact_dt(dst.dt)) {
    return elementwise(c, NPU_V_COPY, dst, &src);
  } else {
    // element-granular COPY2D (exact for any element type)
    std::vector<Dim> loops(cd.begin(), cd.end() - 1);
    ok = for_loops(loops, [&](const int64_t *off) {
      return copy2d_desc(c, in.n, es, bp(src.p, off[1], es), bp(dst.p, off[0], es), in.st[1] * es, in.st[0] * es);
    });
  }
  if (!ok) c.truncate(mark);
  return ok;
}

bool fill(Cmd &c, const TV &dst, const void *value) {
  if (dst.numel() == 0) return true;
  const int es = dst.es;
  if (es <= 0) return false;
  if (vec_exact_dt(dst.dt)) {
    uint8_t tmp[8] = {};
    memcpy(tmp, value, es);
    float f;
    switch (dst.dt) {
    case NPU_DT_F32: memcpy(&f, tmp, 4); break;
    case NPU_DT_BF16: { uint32_t u = (uint32_t)(tmp[0] | (tmp[1] << 8)) << 16; memcpy(&f, &u, 4); break; }
    case NPU_DT_F16: {
      // exact f16 -> f32
      uint16_t h = (uint16_t)(tmp[0] | (tmp[1] << 8));
      uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
      if (e == 0) {
        if (m == 0) u = s;
        else { int sh = 0; while (!(m & 0x400)) { m <<= 1; sh++; } m &= 0x3ff; u = s | ((uint32_t)(127 - 15 + 1 - sh) << 23) | (m << 13); }
      } else if (e == 31) u = s | 0x7f800000u | (m << 13);
      else u = s | ((e + 127 - 15) << 23) | (m << 13);
      memcpy(&f, &u, 4);
      break;
    }
    case NPU_DT_I8: f = (float)(int8_t)tmp[0]; break;
    default: f = (float)tmp[0]; break;  // U8
    }
    // F32 keeps the bit pattern (LD/ST are bitwise for F32), others round-trip exactly
    const float *kp = c.konst(f);
    if (dst.dt == NPU_DT_F32) memcpy(const_cast<float *>(kp), value, 4);
    TV s = tv_scalar(kp, NPU_DT_F32, dst);
    return elementwise(c, NPU_V_COPY, dst, &s);
  }
  // other element types: replicate a pattern with COPY2D (source row stride 0)
  const int64_t P = 256;
  auto *pat = static_cast<uint8_t *>(c.scratch((size_t)(P * es)));
  for (int64_t i = 0; i < P; i++) memcpy(pat + i * es, value, es);
  std::vector<Dim> dims(dst.nd);
  for (int i = 0; i < dst.nd; i++) { dims[i].n = dst.sz[i]; dims[i].st[0] = dst.st[i]; }
  std::vector<Dim> cd = collapse(dims, 1);
  if (cd.empty()) { Dim d; d.n = 1; d.st[0] = 1; cd.push_back(d); }
  Dim in = cd.back();
  std::vector<Dim> loops(cd.begin(), cd.end() - 1);
  size_t mark = c.size();
  bool ok = for_loops(loops, [&](const int64_t *off) {
    char *base = bp(dst.p, off[0], es);
    if (in.st[0] == 1) {
      int64_t full = in.n / P, rem = in.n % P;
      if (full && !copy2d_desc(c, full, P * es, pat, base, 0, P * es)) return false;
      if (rem && !copy2d_desc(c, 1, rem * es, pat, base + full * P * es, 0, 0)) return false;
      return true;
    }
    return copy2d_desc(c, in.n, es, pat, base, 0, in.st[0] * es);
  });
  if (!ok) c.truncate(mark);
  return ok;
}

bool gather_rows(Cmd &c, void *dst, int64_t dst_rs, const void *src, int64_t src_rs, int64_t row_bytes, const void *idx,
                 int idx_dt, int64_t count) {
  if (count == 0 || row_bytes == 0) return true;
  if (!fits_u32(count) || !fits_u32(row_bytes) || !fits_u32(src_rs) || !fits_u32(dst_rs)) return false;
  if (idx_dt != NPU_DT_I32 && idx_dt != NPU_DT_I64) return false;
  npu_d_gather(&c.add(), (uint64_t)count, (uint64_t)row_bytes, src, idx, (unsigned)idx_dt, dst, (uint32_t)src_rs,
               (uint32_t)dst_rs);
  return true;
}

// ------------------------------------------------------------------ GEMM --
namespace {
struct GemmDesc {
  int64_t batch = 1, M = 0, N = 0, K = 0, bdiv = 1;
  const void *A = nullptr, *B = nullptr, *SA = nullptr, *SB = nullptr;
  void *C = nullptr;
  const float *bias = nullptr;
  int dtA = 0, dtB = 0, dtC = 0, dtS = NPU_DT_F16;
  unsigned flags = 0;
  int64_t lda = 0, ldb = 0, ldc = 0, ldsa = 0, ldsb = 0;
  int64_t bsA = 0, bsB = 0, bsC = 0, bsSA = 0, bsSB = 0;
  float alpha = 1.f, beta = 0.f;
};

bool gemm_desc1(Cmd &c, const GemmDesc &g) {
  for (int64_t v : {g.M, g.N, g.K, g.batch, g.bdiv, g.lda, g.ldb, g.ldc, g.ldsa, g.ldsb, g.bsA, g.bsB, g.bsC, g.bsSA, g.bsSB})
    if (!fits_u32(v)) return false;
  npu_gemm_args_t a;
  memset(&a, 0, sizeof(a));
  a.M = (unsigned)g.M; a.N = (unsigned)g.N; a.K = (unsigned)g.K; a.batch = (unsigned)g.batch;
  a.A = g.A; a.SA = g.SA; a.B = g.B; a.SB = g.SB; a.bias = g.bias; a.C = g.C;
  a.dtA = g.dtA; a.dtB = g.dtB; a.dtC = g.dtC; a.dtS = g.dtS; a.flags = g.flags;
  a.lda = (uint32_t)g.lda; a.ldb = (uint32_t)g.ldb; a.ldc = (uint32_t)g.ldc; a.ldsa = (uint32_t)g.ldsa; a.ldsb = (uint32_t)g.ldsb;
  a.bsA = (uint32_t)g.bsA; a.bsB = (uint32_t)g.bsB; a.bsC = (uint32_t)g.bsC; a.bsSA = (uint32_t)g.bsSA; a.bsSB = (uint32_t)g.bsSB;
  a.bdiv = (uint32_t)g.bdiv; a.alpha = g.alpha; a.beta = g.beta;
  npu_desc_t &d = c.add();
  npu_d_gemm(&d, &a);
  d.s[28] = npu_f2u(g.alpha);  // npu_d_gemm maps alpha=beta=0 to alpha=1
  return true;
}

// The GEMM engine holds one A row (K * elemsize(A) <= NpuParams.abufBytes, read from the NPU's capability word;
// NPU_ABUF_BYTES overrides it, 16 KiB if the NPU reports none) and rejects longer ones, so a longer reduction runs
// as K chunks of whole scale blocks: the first applies beta and the bias, later ones add onto C (ACCUM, beta 1).
// A C narrower than fp32 accumulates in fp32 scratch and is rounded once at the end.
int64_t abuf_bytes() {
  static const int64_t v = npurt::abuf_bytes();
  return v;
}

bool gemm_desc(Cmd &c, const GemmDesc &g) {
  const int64_t ebA = npu_dtype_bits((unsigned)g.dtA) / 8;
  int64_t kc = ebA ? abuf_bytes() / ebA / NPU_QBLK * NPU_QBLK : 0;
  if (g.K <= kc) return gemm_desc1(c, g);
  if (kc <= 0 || (g.flags & (NPU_GF_ALPHA_VEC | NPU_GF_BETA_VEC))) return false;
  const bool accum = g.flags & NPU_GF_ACCUM;
  const int64_t sb = npu_dtype_bits((unsigned)(g.dtS == NPU_DT_NONE ? NPU_DT_F16 : g.dtS)) / 8;
  GemmDesc h = g;
  TV cv;  // the caller's C as a [batch, M, N] view
  {
    int64_t sz[3] = {g.batch, g.M, g.N}, st[3] = {g.bsC, g.ldc, 1};
    const int64_t ebC = npu_dtype_bits((unsigned)g.dtC) / 8;
    st[0] /= ebC; st[1] /= ebC;
    cv = tv(g.C, g.dtC, 3, sz, st);
  }
  const bool wide = g.dtC != NPU_DT_F32;
  if (wide) {
    TV t = tv_contig(c.scratch((size_t)(g.batch * g.M * g.N * 4)), NPU_DT_F32, {g.batch, g.M, g.N});
    if (accum && !copy(c, t, cv)) return false;
    h.C = t.p; h.dtC = NPU_DT_F32; h.ldc = g.M > 1 ? g.N * 4 : 0; h.bsC = g.batch > 1 ? g.M * g.N * 4 : 0;
  }
  for (int64_t k0 = 0; k0 < g.K; k0 += kc) {
    GemmDesc p = h;
    p.K = std::min(kc, g.K - k0);
    p.A = static_cast<const char *>(g.A) + k0 * ebA;
    if (g.flags & NPU_GF_B_KN) p.B = static_cast<const char *>(g.B) + k0 * g.ldb;
    else p.B = static_cast<const char *>(g.B) + k0 * npu_dtype_bits((unsigned)g.dtB) / 8;
    if (g.SA && !(g.flags & NPU_GF_SA_ROW)) p.SA = static_cast<const char *>(g.SA) + k0 / NPU_QBLK * sb;
    if (g.SB && !(g.flags & NPU_GF_SB_ROW)) p.SB = static_cast<const char *>(g.SB) + k0 / NPU_QBLK * sb;
    if (k0) {
      p.flags |= NPU_GF_ACCUM;
      p.beta = 1.f;
      p.bias = nullptr;
    }
    if (!gemm_desc1(c, p)) return false;
  }
  return !wide || copy(c, cv, tv_contig(h.C, NPU_DT_F32, 3, cv.sz));
}
}  // namespace

bool matmul(Cmd &c, const TV &out, const TV &a, const TV &bm, const float *bias, float alpha, float beta, bool accum,
            int64_t bdiv) {
  if (out.nd != 3 || a.nd != 3 || bm.nd != 3) return false;
  if (!is_float_dt(out.dt) || !is_float_dt(a.dt) || !is_float_dt(bm.dt)) return false;
  const int64_t batch = out.sz[0], M = out.sz[1], N = out.sz[2], K = a.sz[2];
  if (a.sz[0] != batch || a.sz[1] != M || bm.sz[1] != K || bm.sz[2] != N) return false;
  if (bdiv < 1 || bm.sz[0] * bdiv != batch) {
    if (!(bdiv == 1 && bm.sz[0] == batch)) return false;
  }
  if (batch == 0 || M == 0 || N == 0) return true;
  if (K == 0) {  // the engine rejects K = 0: an empty sum is 0, but beta * C and the bias are left to the CPU
    if (accum || bias) return false;
    const float zero = 0.f;
    TV z = tv_scalar(c.konst(zero), NPU_DT_F32, out);
    return elementwise(c, NPU_V_COPY, out, &z);
  }
  size_t mark = c.size();
  auto fail = [&] { c.truncate(mark); return false; };

  TV A = a;
  if (!(K <= 1 || A.st[2] == 1)) {
    // A stored transposed (M at unit stride): I_M x A on the MXU, A read as an N x K B operand (exact). A VEC
    // copy would stream one element per row (the VXU reads columns at stride 0 or 1).
    bool done = false;
    if (M > 1 && M <= 512 && A.st[1] == 1) {
      const int64_t es = a.es;
      void *ip = c.scratch((size_t)(M * M * es));
      std::memset(ip, 0, (size_t)(M * M * es));
      for (int64_t i = 0; i < M; i++) {
        char *e = static_cast<char *>(ip) + (i * M + i) * es;
        if (a.dt == NPU_DT_F32) { const float one = 1.f; std::memcpy(e, &one, 4); }
        else { const uint16_t one = a.dt == NPU_DT_BF16 ? 0x3f80 : 0x3c00; std::memcpy(e, &one, 2); }
      }
      int64_t isz[3] = {batch, M, M}, ist[3] = {0, M, 1};
      TV I = tv(ip, a.dt, 3, isz, ist);
      I.es = es;
      TV dst = tv_contig(c.scratch((size_t)(batch * M * K * es)), a.dt, {batch, M, K});
      dst.es = es;
      done = matmul(c, dst, I, a, nullptr, 1.f, 0.f, false, 1);
      if (done) A = dst;
    }
    if (!done && !compact_copy(c, a, &A)) return fail();
  }
  TV B = bm;
  bool kn;
  if (N <= 1 || B.st[2] == 1) kn = true;
  else if (K <= 1 || B.st[1] == 1) kn = false;
  else {
    if (!compact_copy(c, bm, &B)) return fail();
    kn = true;
  }
  TV C = out;
  bool c_tmp = !(N <= 1 || C.st[2] == 1);
  if (c_tmp) {
    void *buf = c.scratch((size_t)(batch * M * N * out.es));
    C = tv_contig(buf, out.dt, {batch, M, N});
    if (accum && !copy(c, C, out)) return fail();
  }
  GemmDesc g;
  g.batch = batch; g.M = M; g.N = N; g.K = K; g.bdiv = bdiv;
  g.A = A.p; g.dtA = A.dt; g.lda = (M > 1 ? A.st[1] : 0) * A.es; g.bsA = (batch > 1 ? A.st[0] : 0) * A.es;
  g.B = B.p; g.dtB = B.dt;
  if (kn) g.ldb = (K > 1 ? B.st[1] : 0) * B.es;
  else g.ldb = (N > 1 ? B.st[2] : 0) * B.es;
  g.bsB = (bm.sz[0] > 1 ? B.st[0] : 0) * B.es;
  g.C = C.p; g.dtC = C.dt; g.ldc = (M > 1 ? C.st[1] : 0) * C.es; g.bsC = (batch > 1 ? C.st[0] : 0) * C.es;
  g.flags = (kn ? NPU_GF_B_KN : 0) | (accum ? NPU_GF_ACCUM : 0);
  g.bias = bias; g.alpha = alpha; g.beta = accum ? beta : 0.f;
  if (!gemm_desc(c, g)) return fail();
  if (c_tmp && !copy(c, out, C)) return fail();
  return true;
}

bool linear_w4a8(Cmd &c, const TV &out, const TV &x, const void *qw, const void *sw, const float *bias, int64_t N) {
  if (out.nd != 2 || x.nd != 2) return false;
  if (!is_float_dt(x.dt) || !is_float_dt(out.dt)) return false;
  const int64_t M = x.sz[0], K = x.sz[1];
  if (out.sz[0] != M || out.sz[1] != N) return false;
  if (M == 0 || N == 0) return true;
  if (K == 0) return false;
  const int64_t nblk = (K + NPU_QBLK - 1) / NPU_QBLK;
  size_t mark = c.size();
  auto fail = [&] { c.truncate(mark); return false; };
  // 1. activations -> int8 + fp16 block scales (VXU QUANT_Q8)
  auto *q = static_cast<int8_t *>(c.scratch((size_t)(M * K)));
  auto *sa = static_cast<uint16_t *>(c.scratch((size_t)(M * nblk * 2)));
  TV qv = tv_contig(q, NPU_DT_I8, {M, K});
  TV sv = tv_contig(sa, NPU_DT_F16, {M, nblk});
  {
    VS s0, s1, d, s2;
    s0.p = x.p; s0.dt = x.dt; s0.rs = x.st[0] * x.es; s0.cs = x.st[1];
    d.p = qv.p; d.dt = NPU_DT_I8; d.rs = K; d.cs = 1;
    s2.p = sv.p; s2.dt = NPU_DT_F16; s2.rs = nblk * 2; s2.cs = 1;
    float imm[4] = {0.f, 0.f, 0.f, 0.f};
    if (M == 1) { s0.rs = 0; d.rs = 0; s2.rs = 0; }
    if (!vec_desc(c, NPU_V_QUANT_Q8, M, K, 1, s0, s1, d, s2, imm)) return fail();
  }
  // 2. block-scaled INT8 x INT4 GEMM, fp32 accumulation, output in out's dtype
  TV C = out;
  bool c_tmp = !(N <= 1 || C.st[1] == 1);
  if (c_tmp) C = tv_contig(c.scratch((size_t)(M * N * out.es)), out.dt, {M, N});
  GemmDesc g;
  g.M = M; g.N = N; g.K = K;
  g.A = q; g.dtA = NPU_DT_I8; g.lda = M > 1 ? K : 0;
  g.SA = sa; g.ldsa = M > 1 ? nblk * 2 : 0;
  g.B = qw; g.dtB = NPU_DT_I4; g.ldb = (K + 1) / 2;
  g.SB = sw; g.ldsb = nblk * 2; g.dtS = NPU_DT_F16;
  g.C = C.p; g.dtC = C.dt; g.ldc = M > 1 ? C.st[0] * C.es : 0;
  g.bias = bias;
  if (!gemm_desc(c, g)) return fail();
  if (c_tmp && !copy(c, out, C)) return fail();
  return true;
}

// ------------------------------------------------------------------ SDPA --
bool sdpa(Cmd &c, const TV &out, const TV &q, const TV &k, const TV &v, const TV *mask, bool causal, float scale) {
  if (q.nd != 4 || k.nd != 4 || v.nd != 4 || out.nd != 4) return false;
  for (const TV *t : {&q, &k, &v, &out})
    if (!is_float_dt(t->dt)) return false;
  const int64_t B = q.sz[0], Hq = q.sz[1], Lq = q.sz[2], D = q.sz[3];
  const int64_t Hkv = k.sz[1], Lk = k.sz[2], Dv = v.sz[3];
  if (k.sz[0] != B || v.sz[0] != B || v.sz[1] != Hkv || v.sz[2] != Lk || k.sz[3] != D) return false;
  if (out.sz[0] != B || out.sz[1] != Hq || out.sz[2] != Lq || out.sz[3] != Dv) return false;
  if (Hkv == 0 || Hq % Hkv) return false;
  if (B == 0 || Hq == 0 || Lq == 0 || Dv == 0) return true;
  if (Lk == 0) return false;
  for (const TV *t : {&q, &k, &v, &out})
    if (t->sz[3] > 1 && t->st[3] != 1) return false;
  if (mask) {
    if (mask->nd != 4 || !is_float_dt(mask->dt)) return false;
    if (mask->sz[0] != B || mask->sz[1] != Hq || mask->sz[2] != Lq || mask->sz[3] != Lk) return false;
  }
  const int64_t G = Hq / Hkv;
  size_t mark = c.size();
  auto fail = [&] { c.truncate(mark); return false; };
  float *S = static_cast<float *>(c.scratch((size_t)(Hq * Lq * Lk * 4)));
  for (int64_t b = 0; b < B; b++) {
    GemmDesc g1;  // S = scale * Q K^T     (per head h, K/V head h / G)
    g1.batch = Hq; g1.M = Lq; g1.N = Lk; g1.K = D; g1.bdiv = G;
    g1.A = bp(q.p, b * q.st[0], q.es); g1.dtA = q.dt; g1.lda = (Lq > 1 ? q.st[2] : 0) * q.es;
    g1.bsA = (Hq > 1 ? q.st[1] : 0) * q.es;
    g1.B = bp(k.p, b * k.st[0], k.es); g1.dtB = k.dt; g1.ldb = (Lk > 1 ? k.st[2] : 0) * k.es;
    g1.bsB = (Hkv > 1 ? k.st[1] : 0) * k.es;
    g1.C = S; g1.dtC = NPU_DT_F32; g1.ldc = Lk * 4; g1.bsC = Lq * Lk * 4;
    g1.alpha = scale;
    if (!gemm_desc(c, g1)) return fail();
    // P = softmax(S + mask) with optional top-left causal mask, in place
    VS s0, s1, d, s2;
    s0.p = S; s0.dt = NPU_DT_F32; s0.rs = Lk * 4; s0.cs = 1; s0.bs = Lq * Lk * 4;
    d = s0;
    if (mask) {
      s2.p = bp(mask->p, b * mask->st[0], mask->es); s2.dt = mask->dt;
      s2.rs = mask->st[2] * mask->es; s2.cs = mask->st[3]; s2.bs = mask->st[1] * mask->es;
    }
    if (Lq == 1) { s0.rs = d.rs = s2.rs = 0; }
    if (Hq == 1) { s0.bs = d.bs = s2.bs = 0; }
    float imm[4] = {1.f, 0.f, causal ? 0.f : -1.f, 0.f};
    if (!vec_desc(c, NPU_V_SOFTMAX, Lq, Lk, Hq, s0, s1, d, s2, imm)) return fail();
    GemmDesc g2;  // O = P V
    g2.batch = Hq; g2.M = Lq; g2.N = Dv; g2.K = Lk; g2.bdiv = G;
    g2.A = S; g2.dtA = NPU_DT_F32; g2.lda = Lk * 4; g2.bsA = Lq * Lk * 4;
    g2.B = bp(v.p, b * v.st[0], v.es); g2.dtB = v.dt; g2.flags = NPU_GF_B_KN;
    g2.ldb = (Lk > 1 ? v.st[2] : 0) * v.es; g2.bsB = (Hkv > 1 ? v.st[1] : 0) * v.es;
    g2.C = bp(out.p, b * out.st[0], out.es); g2.dtC = out.dt; g2.ldc = (Lq > 1 ? out.st[2] : 0) * out.es;
    g2.bsC = (Hq > 1 ? out.st[1] : 0) * out.es;
    if (!gemm_desc(c, g2)) return fail();
    // flags: gemm_desc ORs nothing else; KN set above
  }
  return true;
}

}  // namespace npuk
