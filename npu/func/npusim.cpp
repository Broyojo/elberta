#include "npusim.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads() { return 1; }
#endif

namespace npu {

// ------------------------------------------------------------ numerics ----
float bf16_to_f32(uint16_t h) { return npu_u2f((uint32_t)h << 16); }

uint16_t f32_to_bf16(float f) {
  uint32_t u = npu_f2u(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);  // quiet NaN
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return (uint16_t)(u >> 16);
}

float f16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {  // subnormal
      int sh = 0;
      while (!(m & 0x400)) { m <<= 1; sh++; }
      m &= 0x3ff;
      u = s | ((uint32_t)(127 - 15 + 1 - sh) << 23) | (m << 13);
    }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 127 - 15) << 23) | (m << 13);
  return npu_u2f(u);
}

uint16_t f32_to_f16(float f) {
  uint32_t u = npu_f2u(f);
  uint16_t s = (uint16_t)((u >> 16) & 0x8000);
  uint32_t a = u & 0x7fffffffu;
  if (a > 0x7f800000u) return s | 0x7e00;           // NaN
  if (a >= 0x477ff000u) return s | 0x7c00;          // overflow -> inf (RNE threshold 65520)
  if (a < 0x33000001u) return s;                    // < half of min subnormal -> 0
  int e = (int)(a >> 23) - 127;
  uint32_t m = (a & 0x7fffff) | 0x800000;
  if (e < -14) {  // subnormal result
    int sh = -14 - e + 13;
    uint32_t r = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return s | (uint16_t)r;
  }
  uint32_t r = m >> 13, rem = m & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++;
  uint32_t ee = (uint32_t)(e + 15);
  if (r & 0x800) { r >>= 1; ee++; }
  if (ee >= 31) return s | 0x7c00;
  return s | (uint16_t)(ee << 10) | (uint16_t)(r & 0x3ff);
}

static inline unsigned esize(unsigned dt) { return dt == NPU_DT_I4 ? 1 : npu_dtype_bits(dt) / 8; }

float load_elem(const uint8_t *p, unsigned dt, int64_t idx) {
  switch (dt) {
  case NPU_DT_F32: { float v; memcpy(&v, p + idx * 4, 4); return v; }
  case NPU_DT_BF16: { uint16_t h; memcpy(&h, p + idx * 2, 2); return bf16_to_f32(h); }
  case NPU_DT_F16: { uint16_t h; memcpy(&h, p + idx * 2, 2); return f16_to_f32(h); }
  case NPU_DT_I8: return (float)(int8_t)p[idx];
  case NPU_DT_U8: return (float)p[idx];
  case NPU_DT_I32: { int32_t v; memcpy(&v, p + idx * 4, 4); return (float)v; }
  case NPU_DT_I64: { int64_t v; memcpy(&v, p + idx * 8, 8); return (float)v; }
  case NPU_DT_I4: { uint8_t b = p[idx >> 1]; int v = (idx & 1) ? (b >> 4) : (b & 15); return (float)(v >= 8 ? v - 16 : v); }
  default: return 0.f;
  }
}

template <typename T>
static T sat_cast(float v, double lo, double hi) {
  if (std::isnan(v)) return 0;
  double t = std::trunc((double)v);
  return (T)std::min(std::max(t, lo), hi);
}

void store_elem(uint8_t *p, unsigned dt, int64_t idx, float v) {
  switch (dt) {
  case NPU_DT_F32: memcpy(p + idx * 4, &v, 4); break;
  case NPU_DT_BF16: { uint16_t h = f32_to_bf16(v); memcpy(p + idx * 2, &h, 2); break; }
  case NPU_DT_F16: { uint16_t h = f32_to_f16(v); memcpy(p + idx * 2, &h, 2); break; }
  case NPU_DT_I8: p[idx] = (uint8_t)sat_cast<int8_t>(v, -128, 127); break;
  case NPU_DT_U8: p[idx] = sat_cast<uint8_t>(v, 0, 255); break;
  case NPU_DT_I32: { int32_t x = sat_cast<int32_t>(v, -2147483648.0, 2147483647.0); memcpy(p + idx * 4, &x, 4); break; }
  case NPU_DT_I64: { int64_t x = sat_cast<int64_t>(v, -9.2e18, 9.2e18); memcpy(p + idx * 8, &x, 8); break; }
  case NPU_DT_I4: {
    int x = (int)sat_cast<int8_t>(v, -8, 7) & 15;
    uint8_t &b = p[idx >> 1];
    b = (idx & 1) ? (uint8_t)((b & 0x0f) | (x << 4)) : (uint8_t)((b & 0xf0) | x);
    break;
  }
  default: break;
  }
}

// ------------------------------------------------------------ helpers -----
uint32_t Sim::slot(const npu_desc_t &d, unsigned i) const {
  if (i >= 2 && (d.s[1] >> i) & 1u) return (uint32_t)preg[d.s[i] % NPU_NUM_PREGS];
  return d.s[i];
}
uint64_t Sim::addr(const npu_desc_t &d, unsigned i) const {
  if (i >= 2 && (d.s[1] >> i) & 1u) return preg[d.s[i] % NPU_NUM_PREGS];
  return npu_desc_addr(&d, i);
}

void Sim::exec_many(uint64_t va, uint64_t count) {
  for (uint64_t i = 0; i < count; i++) {
    npu_desc_t d;
    memcpy(&d, mem_->ptr(va + i * NPU_DESC_BYTES, NPU_DESC_BYTES, false), NPU_DESC_BYTES);
    mem_->done(va + i * NPU_DESC_BYTES, NPU_DESC_BYTES, false);
    exec(d);
  }
}

void Sim::exec(const npu_desc_t &d) {
  DescStats st;
  st.opcode = NPU_D_OPCODE(d.s[0]);
  switch (st.opcode) {
  case NPU_OP_NOP: case NPU_OP_BARRIER: break;
  case NPU_OP_SETR: preg[d.s[2] % NPU_NUM_PREGS] = npu_desc_addr(&d, 6); break;
  case NPU_OP_ADDR: preg[d.s[2] % NPU_NUM_PREGS] += npu_desc_addr(&d, 6); break;
  case NPU_OP_LOADR: {
    uint64_t a = addr(d, 6), v;
    memcpy(&v, mem_->ptr(a, 8, false), 8);
    mem_->done(a, 8, false);
    preg[d.s[2] % NPU_NUM_PREGS] = v;
    st.bytes_rd = 8;
    break;
  }
  case NPU_OP_STORER: {
    uint64_t a = addr(d, 6), v = preg[d.s[2] % NPU_NUM_PREGS];
    memcpy(mem_->ptr(a, 8, true), &v, 8);
    mem_->done(a, 8, true);
    st.bytes_wr = 8;
    break;
  }
  case NPU_OP_GEMM: gemm(d, st); break;
  case NPU_OP_VEC: vec(d, st); break;
  case NPU_OP_GATHER: gather(d, st); break;
  case NPU_OP_COPY2D: copy2d(d, st); break;
  default: error |= 1; break;
  }
  perf[NPU_PERF_BYTES_RD] += st.bytes_rd;
  perf[NPU_PERF_BYTES_WR] += st.bytes_wr;
  perf[NPU_PERF_MACS] += st.macs;
  perf[NPU_PERF_FMACS] += st.fmacs;
  perf[NPU_PERF_VEC_ELEMS] += st.vec_elems;
  perf[NPU_PERF_DESCS] += 1;
  if (trace) trace(d, st);
}

// --------------------------------------------------------------- GEMM -----
static float load_scale(const uint8_t *p, unsigned dtS, int64_t i) {
  return load_elem(p, dtS == NPU_DT_NONE ? NPU_DT_F16 : dtS, i);
}

void Sim::gemm(const npu_desc_t &d, DescStats &st) {
  const uint32_t s0 = d.s[0];
  const unsigned flags = NPU_D_FLAGS(s0), x = NPU_D_X(s0);
  const unsigned dtA = x & 15, dtB = (x >> 4) & 15, dtC = (x >> 8) & 15, dtS = (x >> 12) & 15;
  const int64_t M = slot(d, 2), N = slot(d, 3), K = slot(d, 4);
  const int64_t batch = std::max<uint32_t>(1, slot(d, 5));
  const uint64_t A = addr(d, 6), SA = addr(d, 8), B = addr(d, 10), SB = addr(d, 12), C = addr(d, 14);
  const int64_t lda = slot(d, 16), ldb = slot(d, 17), ldc = slot(d, 18), ldsa = slot(d, 19), ldsb = slot(d, 20);
  const int64_t bsA = slot(d, 21), bsB = slot(d, 22), bsC = slot(d, 23), bsSA = slot(d, 24), bsSB = slot(d, 25);
  const uint64_t bias = addr(d, 26);
  const float alpha = npu_u2f(slot(d, 28)), beta = npu_u2f(slot(d, 29));
  const int64_t bdiv = std::max<uint32_t>(1, slot(d, 30));
  const bool kn = flags & NPU_GF_B_KN, accum = flags & NPU_GF_ACCUM;
  const bool intmode = (dtA == NPU_DT_I8);
  if (intmode && !(dtB == NPU_DT_I8 || dtB == NPU_DT_I4)) { error |= 2; return; }
  if (!intmode && (dtB == NPU_DT_I4 || dtB == NPU_DT_I8)) { error |= 2; return; }
  if (kn && dtB == NPU_DT_I4) { error |= 2; return; }
  const int64_t nblk = (K + NPU_QBLK - 1) / NPU_QBLK;

  st.M = M; st.N = N; st.K = K; st.batch = batch; st.dtA = dtA; st.dtB = dtB; st.dtC = dtC;
  const double eA = npu_dtype_bits(dtA) / 8.0, eB = npu_dtype_bits(dtB) / 8.0, eC = npu_dtype_bits(dtC) / 8.0;
  const double sbytes = npu_dtype_bits(dtS == NPU_DT_NONE ? NPU_DT_F16 : dtS) / 8.0;
  const int64_t nbB = batch / bdiv;  // number of distinct B matrices touched
  st.bytes_a = (uint64_t)(batch * M * K * eA + (SA ? batch * M * ((flags & NPU_GF_SA_ROW) ? 1 : nblk) * sbytes : 0));
  st.bytes_b = (uint64_t)(std::max<int64_t>(1, nbB) * N * K * eB + (SB ? std::max<int64_t>(1, nbB) * N * ((flags & NPU_GF_SB_ROW) ? 1 : nblk) * sbytes : 0));
  st.bytes_c = (uint64_t)(batch * M * N * eC);
  st.bytes_rd = st.bytes_a + st.bytes_b + (accum ? st.bytes_c : 0) + (bias ? N * 4 : 0);
  st.bytes_wr = st.bytes_c;
  if (intmode) st.macs = batch * M * N * K; else st.fmacs = batch * M * N * K;

  for (int64_t b = 0; b < batch; b++) {
    const int64_t gb = b / bdiv;
    // stage A (and its scales) as int8 / float rows
    std::vector<int8_t> ai;
    std::vector<float> af, sa((size_t)M * nblk, 1.f);
    if (intmode) ai.assign((size_t)M * nblk * NPU_QBLK, 0);
    else af.assign((size_t)M * nblk * NPU_QBLK, 0.f);
    for (int64_t m = 0; m < M; m++) {
      uint64_t ra = A + b * bsA + m * lda;
      const uint8_t *pa = mem_->ptr(ra, (size_t)(K * esize(dtA)), false);
      if (intmode) memcpy(&ai[(size_t)m * nblk * NPU_QBLK], pa, (size_t)K);
      else for (int64_t k = 0; k < K; k++) af[(size_t)m * nblk * NPU_QBLK + k] = load_elem(pa, dtA, k);
      mem_->done(ra, (size_t)(K * esize(dtA)), false);
      if (SA) {
        bool row = flags & NPU_GF_SA_ROW;
        uint64_t rs = SA + b * bsSA + m * ldsa;
        size_t n = row ? 1 : nblk;
        const uint8_t *ps = mem_->ptr(rs, n * (size_t)sbytes, false);
        for (int64_t k = 0; k < nblk; k++) sa[(size_t)m * nblk + k] = load_scale(ps, dtS, row ? 0 : k);
        mem_->done(rs, n * (size_t)sbytes, false);
      }
    }
    std::vector<float> biasv;
    if (bias) {
      const uint8_t *pb = mem_->ptr(bias, (size_t)N * 4, false);
      biasv.resize(N);
      memcpy(biasv.data(), pb, (size_t)N * 4);
      mem_->done(bias, (size_t)N * 4, false);
    }
    // KN layout: stage the whole B (column access)
    std::vector<uint8_t> bkn;
    if (kn) {
      bkn.resize((size_t)(K * N * esize(dtB)));
      for (int64_t k = 0; k < K; k++) {
        uint64_t rb = B + gb * bsB + k * ldb;
        memcpy(&bkn[(size_t)(k * N * esize(dtB))], mem_->ptr(rb, (size_t)(N * esize(dtB)), false), (size_t)(N * esize(dtB)));
        mem_->done(rb, (size_t)(N * esize(dtB)), false);
      }
    }
#pragma omp parallel for schedule(static) num_threads(threads > 0 ? threads : omp_get_max_threads()) if (N * M * K > (1 << 16))
    for (int64_t n = 0; n < N; n++) {
      std::vector<int8_t> bi;
      std::vector<float> bf, sb(nblk, 1.f);
      if (intmode) bi.assign((size_t)nblk * NPU_QBLK, 0);
      else bf.assign((size_t)nblk * NPU_QBLK, 0.f);
      if (kn) {
        for (int64_t k = 0; k < K; k++) {
          if (intmode) bi[k] = (int8_t)bkn[(size_t)(k * N + n)];
          else bf[k] = load_elem(bkn.data(), dtB, k * N + n);
        }
      } else {
        uint64_t rb = B + gb * bsB + n * ldb;
        size_t rbytes = dtB == NPU_DT_I4 ? (size_t)((K + 1) / 2) : (size_t)(K * esize(dtB));
        const uint8_t *pb = mem_->ptr(rb, rbytes, false);
        if (dtB == NPU_DT_I4) {
          for (int64_t k = 0; k < K; k++) { int v = (k & 1) ? (pb[k >> 1] >> 4) : (pb[k >> 1] & 15); bi[k] = (int8_t)(v >= 8 ? v - 16 : v); }
        } else if (dtB == NPU_DT_I8) memcpy(bi.data(), pb, (size_t)K);
        else for (int64_t k = 0; k < K; k++) bf[k] = load_elem(pb, dtB, k);
        mem_->done(rb, rbytes, false);
      }
      if (SB) {
        bool row = flags & NPU_GF_SB_ROW;
        uint64_t rs = SB + gb * bsSB + n * ldsb;
        size_t cnt = row ? 1 : nblk;
        const uint8_t *ps = mem_->ptr(rs, cnt * (size_t)sbytes, false);
        for (int64_t k = 0; k < nblk; k++) sb[k] = load_scale(ps, dtS, row ? 0 : k);
        mem_->done(rs, cnt * (size_t)sbytes, false);
      }
      for (int64_t m = 0; m < M; m++) {
        float acc = 0.f;
        for (int64_t k = 0; k < nblk; k++) {
          float part;
          if (intmode) {
            const int8_t *pa = &ai[(size_t)(m * nblk + k) * NPU_QBLK];
            const int8_t *pb = &bi[(size_t)k * NPU_QBLK];
            int32_t dot = 0;
            for (int j = 0; j < NPU_QBLK; j++) dot += (int32_t)pa[j] * (int32_t)pb[j];
            part = (float)dot;
          } else {
            const float *pa = &af[(size_t)(m * nblk + k) * NPU_QBLK];
            const float *pb = &bf[(size_t)k * NPU_QBLK];
            double dot = 0;
            for (int j = 0; j < NPU_QBLK; j++) dot += (double)pa[j] * (double)pb[j];
            part = (float)dot;
          }
          float s = sa[(size_t)m * nblk + k] * sb[k];
          acc = std::fma(part, s, acc);
        }
        float out = alpha * acc;
        uint64_t rc = C + b * bsC + m * ldc;
        uint8_t *pc = mem_->ptr(rc + n * esize(dtC), esize(dtC), true);
        if (accum) out = out + beta * load_elem(pc, dtC, 0);
        if (bias) out = out + biasv[n];
        store_elem(pc, dtC, 0, out);
        mem_->done(rc + n * esize(dtC), esize(dtC), true);
      }
    }
  }
}

// ---------------------------------------------------------------- VEC -----
namespace {
struct Opnd {
  uint64_t base = 0;
  int64_t rs = 0, cs = 0, bs = 0;
  unsigned dt = NPU_DT_F32;
  bool present() const { return base != 0; }
  uint64_t at(int64_t b, int64_t r, int64_t c) const {
    return base + b * bs + r * rs + c * cs * (int64_t)esize(dt) / (dt == NPU_DT_I4 ? 2 : 1);
  }
};

float gelu_erf(float x) { return 0.5f * x * (1.f + std::erf(x * 0.70710678118654752f)); }
float gelu_tanh(float x) {
  const float k = 0.7978845608028654f;
  return 0.5f * x * (1.f + std::tanh(k * (x + 0.044715f * x * x * x)));
}
float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }
float softplusf(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }
}  // namespace

void Sim::vec(const npu_desc_t &d, DescStats &st) {
  const uint32_t s0w = d.s[0];
  const unsigned x = NPU_D_X(s0w);
  Opnd o[3], od;
  o[0].dt = x & 15; o[1].dt = (x >> 4) & 15; od.dt = (x >> 8) & 15; o[2].dt = (x >> 12) & 15;
  const int64_t R = slot(d, 2), Cc = slot(d, 3);
  const unsigned fn = slot(d, 4);
  const int64_t batch = std::max<uint32_t>(1, slot(d, 5));
  o[0].base = addr(d, 6); o[1].base = addr(d, 8); od.base = addr(d, 10); o[2].base = addr(d, 12);
  o[0].rs = (int32_t)slot(d, 14); o[1].rs = (int32_t)slot(d, 15); od.rs = (int32_t)slot(d, 16); o[2].rs = (int32_t)slot(d, 17);
  o[0].cs = (int32_t)slot(d, 18); o[1].cs = (int32_t)slot(d, 19); od.cs = (int32_t)slot(d, 20); o[2].cs = (int32_t)slot(d, 21);
  const float imm0 = npu_u2f(slot(d, 22)), imm1 = npu_u2f(slot(d, 23));
  const int32_t imm2 = (int32_t)slot(d, 24);
  o[0].bs = slot(d, 25); o[1].bs = slot(d, 26); od.bs = slot(d, 27); o[2].bs = slot(d, 28);
  const float imm3 = npu_u2f(slot(d, 29));
  (void)imm3;
  st.fn = fn; st.M = R; st.N = Cc; st.batch = batch;
  st.vec_elems = (uint64_t)(batch * R * Cc);

  auto rd = [&](const Opnd &op, int64_t b, int64_t r, int64_t c) -> float {
    uint64_t a = op.at(b, r, c);
    float v;
    if (op.dt == NPU_DT_I4) {
      // I4: c indexes nibbles; base+rs bytes, nibble index c*cs
      uint64_t nb = op.base + b * op.bs + r * op.rs;
      int64_t ni = c * op.cs;
      const uint8_t *p = mem_->ptr(nb + (ni >> 1), 1, false);
      v = load_elem(p, NPU_DT_I4, ni & 1);
      mem_->done(nb + (ni >> 1), 1, false);
      return v;
    }
    const uint8_t *p = mem_->ptr(a, esize(op.dt), false);
    v = load_elem(p, op.dt, 0);
    mem_->done(a, esize(op.dt), false);
    return v;
  };
  auto wr = [&](const Opnd &op, int64_t b, int64_t r, int64_t c, float v) {
    uint64_t a = op.at(b, r, c);
    uint8_t *p = mem_->ptr(a, esize(op.dt), true);
    store_elem(p, op.dt, 0, v);
    mem_->done(a, esize(op.dt), true);
  };
  auto wr_i64 = [&](const Opnd &op, int64_t b, int64_t r, int64_t c, int64_t v) {
    uint64_t a = op.at(b, r, c);
    uint8_t *p = mem_->ptr(a, esize(op.dt), true);
    if (op.dt == NPU_DT_I64) memcpy(p, &v, 8);
    else if (op.dt == NPU_DT_I32) { int32_t w = (int32_t)v; memcpy(p, &w, 4); }
    else store_elem(p, op.dt, 0, (float)v);
    mem_->done(a, esize(op.dt), true);
  };

  int64_t nsrc = 1;
  if (fn == NPU_V_COLDOT) {
    for (int64_t b = 0; b < batch; b++)
      for (int64_t c = 0; c < Cc; c++) {
        float acc = 0.f;
        for (int64_t r = 0; r < R; r++) acc += rd(o[0], b, r, c) * rd(o[1], b, r, 0);
        wr(od, b, 0, c, acc);
      }
    st.bytes_rd = (uint64_t)(batch * R * Cc * esize(o[0].dt) + batch * R * esize(o[1].dt));
    st.bytes_wr = (uint64_t)(batch * Cc * esize(od.dt));
    return;
  }

  const int64_t rows_total = batch * R;
#pragma omp parallel for schedule(static) num_threads(threads > 0 ? threads : omp_get_max_threads()) if (batch * R * Cc > (1 << 14))
  for (int64_t br = 0; br < rows_total; br++) {
    const int64_t b = br / R, r = br % R;
    std::vector<float> v0(Cc), out(Cc);
    auto load_row = [&](const Opnd &op, std::vector<float> &dst) {
      for (int64_t c = 0; c < Cc; c++) dst[c] = rd(op, b, r, c);
    };
    if (fn < 64) {
      std::vector<float> v1, v2;
      load_row(o[0], v0);
      bool need1 = fn == NPU_V_ADD || fn == NPU_V_SUB || fn == NPU_V_MUL || fn == NPU_V_DIV || fn == NPU_V_MAX ||
                   fn == NPU_V_MIN || fn == NPU_V_FMA || fn == NPU_V_SWIGLU || fn == NPU_V_GEGLU || fn == NPU_V_POW ||
                   fn == NPU_V_CMP_GT || fn == NPU_V_CMP_EQ || fn == NPU_V_WHERE || fn == NPU_V_REM;
      bool need2 = fn == NPU_V_FMA || fn == NPU_V_WHERE;
      if (need1) { v1.resize(Cc); load_row(o[1], v1); }
      if (need2) { v2.resize(Cc); load_row(o[2], v2); }
      for (int64_t c = 0; c < Cc; c++) {
        float a = v0[c], y = 0.f;
        float bb = need1 ? v1[c] : 0.f;
        switch (fn) {
        case NPU_V_COPY: y = a; break;
        case NPU_V_ADD: y = a + imm0 * bb; break;
        case NPU_V_SUB: y = a - bb; break;
        case NPU_V_MUL: y = a * bb; break;
        case NPU_V_DIV: y = a / bb; break;
        case NPU_V_MAX: y = (std::isnan(a) || std::isnan(bb)) ? NAN : std::max(a, bb); break;
        case NPU_V_MIN: y = (std::isnan(a) || std::isnan(bb)) ? NAN : std::min(a, bb); break;
        case NPU_V_FMA: y = std::fma(a, bb, v2[c]); break;
        case NPU_V_AXPBY: y = imm0 * a + imm1; break;
        case NPU_V_EXP: y = std::exp(a); break;
        case NPU_V_LOG: y = std::log(a); break;
        case NPU_V_SQRT: y = std::sqrt(a); break;
        case NPU_V_RSQRT: y = 1.f / std::sqrt(a); break;
        case NPU_V_RECIP: y = 1.f / a; break;
        case NPU_V_TANH: y = std::tanh(a); break;
        case NPU_V_SIGMOID: y = sigmoidf(a); break;
        case NPU_V_SILU: y = a * sigmoidf(a); break;
        case NPU_V_GELU: y = gelu_erf(a); break;
        case NPU_V_GELU_TANH: y = gelu_tanh(a); break;
        case NPU_V_RELU: y = a > 0.f ? a : (std::isnan(a) ? a : 0.f); break;
        case NPU_V_ABS: y = std::fabs(a); break;
        case NPU_V_NEG: y = -a; break;
        case NPU_V_SOFTPLUS: y = softplusf(a); break;
        case NPU_V_SWIGLU: y = a * sigmoidf(a) * bb; break;
        case NPU_V_GEGLU: y = gelu_tanh(a) * bb; break;
        case NPU_V_POW: y = std::pow(a, bb); break;
        case NPU_V_CMP_GT: y = a > bb ? 1.f : 0.f; break;
        case NPU_V_CMP_EQ: y = a == bb ? 1.f : 0.f; break;
        case NPU_V_WHERE: y = a != 0.f ? bb : v2[c]; break;
        case NPU_V_SIN: y = std::sin(a); break;
        case NPU_V_COS: y = std::cos(a); break;
        case NPU_V_ERF: y = std::erf(a); break;
        case NPU_V_FLOOR: y = std::floor(a); break;
        case NPU_V_TRUNC: y = std::trunc(a); break;
        case NPU_V_SOFTCAP: y = imm0 * std::tanh(a / imm0); break;
        case NPU_V_POWS: y = std::pow(a, imm0); break;
        case NPU_V_REM: { float m = std::fmod(a, bb); if (m != 0.f && ((m < 0) != (bb < 0))) m += bb; y = m; break; }
        default: y = 0.f; break;
        }
        out[c] = y;
      }
      for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, out[c]);
    } else if (fn < 96) {
      load_row(o[0], v0);
      if (fn == NPU_V_RARGMAX || fn == NPU_V_RARGMIN) {
        int64_t bi = 0;
        for (int64_t c = 1; c < Cc; c++)
          if (fn == NPU_V_RARGMAX ? (v0[c] > v0[bi]) : (v0[c] < v0[bi])) bi = c;
        wr_i64(od, b, r, 0, bi);
        continue;
      }
      float acc;
      switch (fn) {
      case NPU_V_RSUM: acc = 0; for (auto v : v0) acc += v; acc *= (imm0 == 0.f ? 1.f : imm0); break;
      case NPU_V_RMAX: acc = -INFINITY; for (auto v : v0) acc = std::max(acc, v); break;
      case NPU_V_RMIN: acc = INFINITY; for (auto v : v0) acc = std::min(acc, v); break;
      case NPU_V_RSUMSQ: acc = 0; for (auto v : v0) acc += v * v; break;
      case NPU_V_RPROD: acc = 1; for (auto v : v0) acc *= v; break;
      case NPU_V_RDOT: {
        std::vector<float> v1(Cc); load_row(o[1], v1);
        acc = 0; for (int64_t c = 0; c < Cc; c++) acc += v0[c] * v1[c];
        break;
      }
      default: acc = 0; break;
      }
      wr(od, b, r, 0, acc);
    } else {
      switch (fn) {
      case NPU_V_SOFTMAX: case NPU_V_LOGSOFTMAX: {
        load_row(o[0], v0);
        float mx = -INFINITY;
        for (int64_t c = 0; c < Cc; c++) {
          float t = imm0 * v0[c];
          if (imm1 != 0.f) t = imm1 * std::tanh(t / imm1);
          if (o[2].present()) t += rd(o[2], b, r, c);
          if (imm2 >= 0 && c > r + imm2) t = -INFINITY;
          v0[c] = t;
          mx = std::max(mx, t);
        }
        if (mx == -INFINITY) { for (int64_t c = 0; c < Cc; c++) out[c] = fn == NPU_V_SOFTMAX ? 0.f : -INFINITY; }
        else {
          float sum = 0.f;
          for (int64_t c = 0; c < Cc; c++) { out[c] = std::exp(v0[c] - mx); sum += out[c]; }
          if (fn == NPU_V_SOFTMAX) { float inv = 1.f / sum; for (auto &v : out) v *= inv; }
          else { float ls = std::log(sum); for (int64_t c = 0; c < Cc; c++) out[c] = v0[c] - mx - ls; }
        }
        for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, out[c]);
        break;
      }
      case NPU_V_RMSNORM: case NPU_V_L2NORM: {
        load_row(o[0], v0);
        float ss = 0.f;
        for (auto v : v0) ss += v * v;
        float rs = fn == NPU_V_RMSNORM ? 1.f / std::sqrt(ss / (float)Cc + imm0) : 1.f / std::sqrt(ss + imm0);
        for (int64_t c = 0; c < Cc; c++) {
          float w = (fn == NPU_V_RMSNORM && o[1].present()) ? rd(o[1], b, r, c) + imm1 : 1.f;
          out[c] = v0[c] * rs * w;
        }
        for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, out[c]);
        break;
      }
      case NPU_V_LAYERNORM: {
        load_row(o[0], v0);
        float mean = 0.f; for (auto v : v0) mean += v; mean /= (float)Cc;
        float var = 0.f; for (auto v : v0) var += (v - mean) * (v - mean); var /= (float)Cc;
        float rs = 1.f / std::sqrt(var + imm0);
        for (int64_t c = 0; c < Cc; c++) {
          float w = o[1].present() ? rd(o[1], b, r, c) : 1.f, bb = o[2].present() ? rd(o[2], b, r, c) : 0.f;
          out[c] = (v0[c] - mean) * rs * w + bb;
        }
        for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, out[c]);
        break;
      }
      case NPU_V_ROPE: {
        load_row(o[0], v0);
        const int64_t h = Cc / 2;
        for (int64_t i = 0; i < h; i++) {
          float cs = rd(o[1], b, r, i), sn = rd(o[2], b, r, i);
          int64_t i0 = imm2 == 1 ? 2 * i : i, i1 = imm2 == 1 ? 2 * i + 1 : i + h;
          float x0 = v0[i0], x1 = v0[i1];
          out[i0] = x0 * cs - x1 * sn;
          out[i1] = x1 * cs + x0 * sn;
        }
        for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, out[c]);
        break;
      }
      case NPU_V_QUANT_Q8: {
        load_row(o[0], v0);
        if (o[1].present()) for (int64_t c = 0; c < Cc; c++) v0[c] *= rd(o[1], b, r, c);
        const int64_t nb = (Cc + NPU_QBLK - 1) / NPU_QBLK;
        const unsigned dtS = o[2].dt;
        for (int64_t k = 0; k < nb; k++) {
          float amax = 0.f;
          int64_t c1 = std::min<int64_t>(Cc, (k + 1) * NPU_QBLK);
          for (int64_t c = k * NPU_QBLK; c < c1; c++) amax = std::max(amax, std::fabs(v0[c]));
          float s = amax / 127.f;
          // the stored (rounded) scale is the one used to quantise
          uint8_t tmp[4];
          store_elem(tmp, dtS, 0, s);
          float sq = load_elem(tmp, dtS, 0);
          uint64_t sa = o[2].base + b * o[2].bs + r * o[2].rs + k * esize(dtS);
          memcpy(mem_->ptr(sa, esize(dtS), true), tmp, esize(dtS));
          mem_->done(sa, esize(dtS), true);
          for (int64_t c = k * NPU_QBLK; c < c1; c++) {
            float q = sq == 0.f ? 0.f : std::nearbyint(v0[c] / sq);
            out[c] = std::min(127.f, std::max(-127.f, q));
          }
        }
        for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, out[c]);
        break;
      }
      case NPU_V_CUMSUM: {
        load_row(o[0], v0);
        float acc = 0.f;
        for (int64_t c = 0; c < Cc; c++) { acc += v0[c]; wr(od, b, r, c, acc); }
        break;
      }
      case NPU_V_RANK1: {
        load_row(o[0], v0);
        float xr = rd(o[1], b, r, 0);
        for (int64_t c = 0; c < Cc; c++) wr(od, b, r, c, imm0 * v0[c] + xr * rd(o[2], b, 0, c));
        break;
      }
      case NPU_V_ROWDOT: {
        load_row(o[0], v0);
        float acc = 0.f;
        for (int64_t c = 0; c < Cc; c++) acc += v0[c] * rd(o[1], b, 0, c);
        wr(od, b, r, 0, acc);
        break;
      }
      default: break;
      }
    }
  }
  (void)nsrc;
  // footprint accounting (approximate: each present operand row read once)
  auto fp = [&](const Opnd &op, bool rowvec) -> uint64_t {
    if (!op.present()) return 0;
    int64_t rows = op.rs == 0 ? 1 : R, cols = op.cs == 0 ? 1 : Cc;
    if (rowvec) cols = 1;
    int64_t bt = op.bs == 0 ? 1 : batch;
    return (uint64_t)(bt * rows * cols * std::max(1u, esize(op.dt)));
  };
  st.bytes_rd = fp(o[0], false) + fp(o[1], fn == NPU_V_RANK1) + fp(o[2], false);
  bool rowout = (fn >= 64 && fn < 96) || fn == NPU_V_ROWDOT;
  st.bytes_wr = (uint64_t)(batch * R * (rowout ? 1 : Cc) * std::max(1u, esize(od.dt)));
}

// ------------------------------------------------------- GATHER / COPY ----
void Sim::gather(const npu_desc_t &d, DescStats &st) {
  const int64_t cnt = slot(d, 2), rowb = slot(d, 3);
  const unsigned idt = slot(d, 4);
  const uint64_t src = addr(d, 6), idx = addr(d, 8), dst = addr(d, 10);
  const int64_t srs = slot(d, 14), drs = slot(d, 16);
  for (int64_t i = 0; i < cnt; i++) {
    int64_t j;
    if (idt == NPU_DT_I64) { memcpy(&j, mem_->ptr(idx + i * 8, 8, false), 8); mem_->done(idx + i * 8, 8, false); }
    else { int32_t t; memcpy(&t, mem_->ptr(idx + i * 4, 4, false), 4); mem_->done(idx + i * 4, 4, false); j = t; }
    const uint8_t *ps = mem_->ptr(src + j * srs, rowb, false);
    uint8_t *pd = mem_->ptr(dst + i * drs, rowb, true);
    memmove(pd, ps, rowb);
    mem_->done(src + j * srs, rowb, false);
    mem_->done(dst + i * drs, rowb, true);
  }
  st.M = cnt; st.N = rowb;
  st.bytes_rd = cnt * rowb + cnt * (idt == NPU_DT_I64 ? 8 : 4);
  st.bytes_wr = cnt * rowb;
}

void Sim::copy2d(const npu_desc_t &d, DescStats &st) {
  const int64_t rows = slot(d, 2), rowb = slot(d, 3);
  const uint64_t src = addr(d, 6), dst = addr(d, 10);
  const int64_t srs = slot(d, 14), drs = slot(d, 16);
  for (int64_t i = 0; i < rows; i++) {
    const uint8_t *ps = mem_->ptr(src + i * srs, rowb, false);
    uint8_t *pd = mem_->ptr(dst + i * drs, rowb, true);
    memmove(pd, ps, rowb);
    mem_->done(src + i * srs, rowb, false);
    mem_->done(dst + i * drs, rowb, true);
  }
  st.M = rows; st.N = rowb;
  st.bytes_rd = rows * rowb;
  st.bytes_wr = rows * rowb;
}

std::string desc_to_string(const npu_desc_t &d) {
  std::ostringstream os;
  os << "op=0x" << std::hex << NPU_D_OPCODE(d.s[0]) << " flags=0x" << NPU_D_FLAGS(d.s[0]) << " x=0x" << NPU_D_X(d.s[0])
     << std::dec;
  for (int i = 1; i < NPU_DESC_WORDS; i++) if (d.s[i]) os << " s" << i << "=" << d.s[i];
  return os.str();
}

}  // namespace npu
