#include "npusim.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <sched.h>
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
    __atomic_thread_fence(__ATOMIC_SEQ_CST);  // earlier results are visible before the flag (another tile may wait on it)
    memcpy(mem_->ptr(a, 8, true), &v, 8);
    mem_->done(a, 8, true);
    st.bytes_wr = 8;
    break;
  }
  case NPU_OP_WAITR: {
    // host emulation: another thread (CPU or another NPU context) bumps the word
    uint64_t a = addr(d, 6), t = preg[d.s[2] % NPU_NUM_PREGS], polls = 0, v;
    const volatile uint64_t *w = (const volatile uint64_t *)mem_->ptr(a, 8, false);
    for (;;) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      v = *w;
      polls++;
      if ((int64_t)(v - t) >= 0) break;
      if (d.s[4] && polls >= d.s[4]) { error |= NPU_ERR_WAIT_TIMEOUT; break; }
      sched_yield();
    }
    mem_->done(a, 8, false);
    st.bytes_rd = 8 * polls;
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

// K * elemsize(A) above the A buffer: K chunks of kc = abuf_bytes / elemsize(A), as the RTL sequencer issues them
// (NPU_CAPS_KSPLIT; npu/rtl/.../NpuRoCC.scala).  Later chunks accumulate onto C (ACCUM, beta 1, no bias or beta
// vector; an alpha vector stays) and the K-indexed operand addresses advance by one chunk.
void Sim::gemm(const npu_desc_t &d, DescStats &st) {
  const unsigned flags = NPU_D_FLAGS(d.s[0]), x = NPU_D_X(d.s[0]);
  const unsigned dtA = x & 15, dtB = (x >> 4) & 15, dtS0 = (x >> 12) & 15;
  auto esh = [](unsigned dt) { return dt == NPU_DT_F32 ? 2u : dt == NPU_DT_I8 ? 0u : 1u; };  // as the RTL's eshOf
  const uint64_t K = slot(d, 4);
  if ((K << esh(dtA)) <= abuf_bytes) return gemm1(d, st);
  if (NPU_D_FLAGS(d.s[0]) & NPU_GF_A_KM) { error |= 2; return; }  // A stored K x M: one A buffer
  npu_desc_t r = d;  // resolved: no indirect slots
  r.s[1] = 0;
  for (unsigned i = 2; i < NPU_DESC_WORDS; i++) r.s[i] = slot(d, i);
  for (unsigned i : {6u, 8u, 10u, 12u, 14u, 26u}) {
    const uint64_t a = addr(d, i);
    r.s[i] = (uint32_t)a;
    r.s[i + 1] = (uint32_t)(a >> 32);
  }
  const uint64_t kc = abuf_bytes >> esh(dtA);
  const uint64_t dS = kc / NPU_QBLK << esh(dtS0 == NPU_DT_NONE ? NPU_DT_F16 : dtS0);
  const uint64_t dB = (flags & NPU_GF_B_KN) ? kc * r.s[17] : dtB == NPU_DT_I4 ? kc / 2 : kc << esh(dtB);
  uint64_t a = npu_desc_addr(&r, 6), sa = npu_desc_addr(&r, 8), b = npu_desc_addr(&r, 10), sb = npu_desc_addr(&r, 12);
  for (uint64_t k0 = 0; k0 < K; k0 += kc) {
    npu_desc_t c = r;
    c.s[4] = (uint32_t)std::min(kc, K - k0);
    npu_desc_set_addr(&c, 6, a); npu_desc_set_addr(&c, 8, sa);
    npu_desc_set_addr(&c, 10, b); npu_desc_set_addr(&c, 12, sb);
    if (k0) {
      const unsigned fl = (flags | NPU_GF_ACCUM) & ~(unsigned)NPU_GF_BETA_VEC;
      c.s[0] = (r.s[0] & ~0xff00u) | (fl << 8);
      c.s[29] = npu_f2u(1.f);
      if (!(flags & NPU_GF_ALPHA_VEC)) npu_desc_set_addr(&c, 26, 0);
    }
    DescStats cs;
    gemm1(c, cs);
    if (!k0) st = cs;
    else {
      st.bytes_rd += cs.bytes_rd; st.bytes_wr += cs.bytes_wr; st.bytes_a += cs.bytes_a; st.bytes_b += cs.bytes_b;
      st.macs += cs.macs; st.fmacs += cs.fmacs;
    }
    a += abuf_bytes;
    if (sa && !(flags & NPU_GF_SA_ROW)) sa += dS;
    b += dB;
    if (sb && !(flags & NPU_GF_SB_ROW)) sb += dS;
  }
  st.K = K;
}

void Sim::gemm1(const npu_desc_t &d, DescStats &st) {
  const uint32_t s0 = d.s[0];
  const unsigned flags = NPU_D_FLAGS(s0), x = NPU_D_X(s0);
  const unsigned dtA = x & 15, dtB = (x >> 4) & 15, dtC = (x >> 8) & 15, dtS = (x >> 12) & 15;
  const int64_t M = slot(d, 2), N = slot(d, 3), K = slot(d, 4);
  const int64_t batch = std::max<uint32_t>(1, slot(d, 5));
  const uint64_t A = addr(d, 6), SA = addr(d, 8), B = addr(d, 10), SB = addr(d, 12), C = addr(d, 14);
  const int64_t lda = slot(d, 16), ldb = slot(d, 17), ldc = slot(d, 18), ldsa = slot(d, 19), ldsb = slot(d, 20);
  const int64_t bsA = slot(d, 21), bsB = slot(d, 22), bsC = slot(d, 23), bsSA = slot(d, 24), bsSB = slot(d, 25);
  const bool avec = flags & NPU_GF_ALPHA_VEC, bvec = flags & NPU_GF_BETA_VEC;
  const uint64_t svec = (avec || bvec) ? addr(d, 26) : 0;           // per-batch scale vector
  const uint64_t bias = (avec || bvec) ? 0 : addr(d, 26);
  const int64_t sstride = slot(d, 31) ? slot(d, 31) : 4;
  const float alpha0 = npu_u2f(slot(d, 28)), beta0 = npu_u2f(slot(d, 29));
  const int64_t bdiv = std::max<uint32_t>(1, slot(d, 30));
  const bool kn = flags & NPU_GF_B_KN, accum = flags & NPU_GF_ACCUM;
  const bool intmode = (dtA == NPU_DT_I8);
  const bool km = flags & NPU_GF_A_KM;  // A[m][k] at A + k * lda + m * elemsize: float A, no SA
  if (km && (intmode || SA || !akm)) { error |= 2; return; }
  if (intmode && !(dtB == NPU_DT_I8 || dtB == NPU_DT_I4)) { error |= 2; return; }
  if (!intmode && (dtB == NPU_DT_I4 || dtB == NPU_DT_I8)) { error |= 2; return; }
  // the rest of the RTL's descriptor check (GemmEngine cOk): float A unless int8, float C, float or no scales,
  // 0 < K * elemsize(A) <= A-buffer row
  auto fp = [](unsigned t) { return t == NPU_DT_F32 || t == NPU_DT_BF16 || t == NPU_DT_F16; };
  if ((!intmode && !fp(dtA)) || !fp(dtC) || !(fp(dtS) || dtS == NPU_DT_NONE) || K == 0 ||
      (uint64_t)K * npu_dtype_bits(dtA) / 8 > abuf_bytes) { error |= 2; return; }
  const int64_t nblk = (K + NPU_QBLK - 1) / NPU_QBLK;

  st.M = M; st.N = N; st.K = K; st.batch = batch; st.dtA = dtA; st.dtB = dtB; st.dtC = dtC;
  const double eA = npu_dtype_bits(dtA) / 8.0, eB = npu_dtype_bits(dtB) / 8.0, eC = npu_dtype_bits(dtC) / 8.0;
  const double sbytes = npu_dtype_bits(dtS == NPU_DT_NONE ? NPU_DT_F16 : dtS) / 8.0;
  const int64_t nbB = batch / bdiv;  // number of distinct B matrices touched
  st.bytes_a = (uint64_t)(batch * M * K * eA + (SA ? batch * M * ((flags & NPU_GF_SA_ROW) ? 1 : nblk) * sbytes : 0));
  st.bytes_b = (uint64_t)(std::max<int64_t>(1, nbB) * N * K * eB + (SB ? std::max<int64_t>(1, nbB) * N * ((flags & NPU_GF_SB_ROW) ? 1 : nblk) * sbytes : 0));
  st.bytes_c = (uint64_t)(batch * M * N * eC);
  st.bytes_rd = st.bytes_a + st.bytes_b + (accum ? st.bytes_c : 0) + (bias ? N * 4 : 0) + (svec ? batch * 4 : 0);
  st.bytes_wr = st.bytes_c;
  if (intmode) st.macs = batch * M * N * K; else st.fmacs = batch * M * N * K;

  for (int64_t b = 0; b < batch; b++) {
    const int64_t gb = b / bdiv;
    float alpha = alpha0, beta = beta0;
    if (svec) {
      const uint8_t *ps = mem_->ptr(svec + b * sstride, 4, false);
      float v;
      memcpy(&v, ps, 4);
      mem_->done(svec + b * sstride, 4, false);
      if (avec) alpha = v;
      if (bvec) beta = v;
    }
    // stage A (and its scales) as int8 / float rows
    std::vector<int8_t> ai;
    std::vector<float> af, sa((size_t)M * nblk, 1.f);
    if (intmode) ai.assign((size_t)M * nblk * NPU_QBLK, 0);
    else af.assign((size_t)M * nblk * NPU_QBLK, 0.f);
    if (km) {  // K rows of M elements
      for (int64_t k = 0; k < K; k++) {
        uint64_t ra = A + b * bsA + k * lda;
        const uint8_t *pa = mem_->ptr(ra, (size_t)(M * esize(dtA)), false);
        for (int64_t m = 0; m < M; m++) af[(size_t)m * nblk * NPU_QBLK + k] = load_elem(pa, dtA, m);
        mem_->done(ra, (size_t)(M * esize(dtA)), false);
      }
    }
    for (int64_t m = 0; m < M && !km; m++) {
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
    // (int4 rows pack two columns per byte, low nibble first)
    std::vector<uint8_t> bkn;
    const size_t knRow = dtB == NPU_DT_I4 ? (size_t)((N + 1) / 2) : (size_t)(N * esize(dtB));
    if (kn) {
      bkn.resize((size_t)K * knRow);
      for (int64_t k = 0; k < K; k++) {
        uint64_t rb = B + gb * bsB + k * ldb;
        memcpy(&bkn[(size_t)k * knRow], mem_->ptr(rb, knRow, false), knRow);
        mem_->done(rb, knRow, false);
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
          if (dtB == NPU_DT_I4) {
            uint8_t byte = bkn[(size_t)k * knRow + (size_t)(n >> 1)];
            int v = (n & 1) ? (byte >> 4) : (byte & 15);
            bi[k] = (int8_t)(v >= 8 ? v - 16 : v);
          } else if (intmode) bi[k] = (int8_t)bkn[(size_t)(k * N + n)];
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
            // FP mode: acc = fma(a_k, b_k, acc) sequentially over k (scales unsupported)
            const float *pa = &af[(size_t)(m * nblk + k) * NPU_QBLK];
            const float *pb = &bf[(size_t)k * NPU_QBLK];
            const int lim = (int)std::min<int64_t>(NPU_QBLK, K - k * NPU_QBLK);
            for (int j = 0; j < lim; j++) acc = std::fma(pa[j], pb[j], acc);
            continue;
          }
          float s = sa[(size_t)m * nblk + k] * sb[k];
          acc = std::fma(part, s, acc);
        }
        float out = alpha * acc;
        uint64_t rc = C + b * bsC + m * ldc;
        uint8_t *pc = mem_->ptr(rc + n * esize(dtC), esize(dtC), true);
        if (accum) out = out + beta * load_elem(pc, dtC, 0);
        if (bias) out = out + biasv[n];
        if (std::isnan(out)) out = npu_u2f(0x7fc00000u);  // canonical NaN
        store_elem(pc, dtC, 0, out);
        mem_->done(rc + n * esize(dtC), esize(dtC), true);
      }
    }
  }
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
