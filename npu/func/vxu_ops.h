// Bit-exact lane semantics of the VXU uops.  Header-only so that RTL
// testbenches (Verilator C++) and the functional model share one definition.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#include "npu_isa.h"

namespace npu {
float bf16_to_f32(uint16_t h);
uint16_t f32_to_bf16(float f);
float f16_to_f32(uint16_t h);
uint16_t f32_to_f16(float f);

namespace vxu {

inline uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float fromb(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
constexpr uint32_t QNAN = 0x7fc00000u;

inline float fmax_nan(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return fromb(QNAN);
  return a > b ? a : b;
}
inline float fmin_nan(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return fromb(QNAN);
  return a < b ? a : b;
}

// seed tables: 9 significant bits, values in (1, 2]
inline uint32_t rcp_table(unsigned i) {  // 2 / (1 + (i+0.5)/128) * 256, rounded
  return (uint32_t)std::llround(512.0 / (1.0 + (i + 0.5) / 128.0));
}
inline uint32_t rsq_table(unsigned idx) {  // 2 / sqrt(m_mid) * 256, m in [1,4)
  unsigned p = idx >> 6, j = idx & 63;
  double m = (1.0 + (j + 0.5) / 64.0) * (p ? 2.0 : 1.0);
  return (uint32_t)std::llround(512.0 / std::sqrt(m));
}

// x * 2^n exactly, then flush-to-zero / overflow to inf
inline float ldexp_ftz(float a, float nb) {
  if (std::isnan(a) || std::isnan(nb)) return fromb(QNAN);
  if (std::isinf(a) || a == 0.f) return a;
  double n = std::max(-400.0, std::min(400.0, (double)nb));
  double r = std::ldexp((double)a, (int)n);
  if (std::fabs(r) < 1.1754943508222875e-38) return std::signbit(r) ? -0.f : 0.f;
  if (std::fabs(r) > 3.4028234663852886e38) return std::signbit(r) ? -INFINITY : INFINITY;
  return (float)r;  // exact
}

inline float tblrcp(float a) {
  uint32_t u = bits(a), sgn = u & 0x80000000u, e = (u >> 23) & 0xff, m = u & 0x7fffff;
  if (e == 0xff) return m ? fromb(QNAN) : fromb(sgn);            // nan / inf -> +-0
  if (e == 0) return fromb(sgn | 0x7f800000u);                   // 0 / subnormal -> +-inf
  int ex = (int)e - 127;
  int re = -ex - 1;                                              // result exponent
  uint32_t t = rcp_table(m >> 16);                               // 257..510 (x/256)
  // t/256 in (1,2]: normalise
  int te = 0;
  while (t >= 512) { t >>= 1; te++; }                            // (not reached: t <= 510)
  double v = std::ldexp((double)t, re - 8 + te);
  if (re < -126) return fromb(sgn);
  return fromb(sgn | bits((float)v));
}

inline float tblrsq(float a) {
  uint32_t u = bits(a), sgn = u & 0x80000000u, e = (u >> 23) & 0xff, m = u & 0x7fffff;
  if (e == 0xff) return m ? fromb(QNAN) : (sgn ? fromb(QNAN) : 0.f);
  if (e == 0) return INFINITY;                                   // +-0 / subnormal
  if (sgn) return fromb(QNAN);
  int ex = (int)e - 127;
  int p = ex & 1;
  int eeven = ex - p;
  uint32_t t = rsq_table((unsigned)(p << 6) | (m >> 17));
  return (float)std::ldexp((double)t, -eeven / 2 - 1 - 8);
}

inline float getexp(float a) {
  uint32_t e = (bits(a) >> 23) & 0xff;
  if (e == 0) return -127.f;
  if (e == 0xff) return 128.f;
  return (float)((int)e - 127);
}
inline float getmant(float a) { return fromb((bits(a) & 0x7fffffu) | 0x3f800000u); }

inline float rnddt(float a, unsigned dt) {
  if (dt == NPU_DT_F16) return f16_to_f32(f32_to_f16(a));
  if (dt == NPU_DT_BF16) return bf16_to_f32(f32_to_bf16(a));
  return a;
}

inline float canon(float x) { return std::isnan(x) ? fromb(QNAN) : x; }

// Arithmetic results that are NaN are the canonical quiet NaN (RISC-V rule);
// MOV/ABS/NEG/COPYSIGN/SEL are bitwise and keep payloads.
inline float alu_raw(unsigned opc, float a, float b, float c, unsigned dt2);
inline float alu(unsigned opc, float a, float b, float c, unsigned dt2) {
  float r = alu_raw(opc, a, b, c, dt2);
  switch (opc) {
  case NPU_U_MOV: case NPU_U_ABS: case NPU_U_NEG: case NPU_U_COPYSIGN: case NPU_U_SEL: return r;
  default: return canon(r);
  }
}
inline float alu_raw(unsigned opc, float a, float b, float c, unsigned dt2) {
  switch (opc) {
  case NPU_U_ADD: return a + b;
  case NPU_U_SUB: return a - b;
  case NPU_U_MUL: return a * b;
  case NPU_U_FMA: return std::fma(a, b, c);
  case NPU_U_FNMA: return std::fma(-a, b, c);
  case NPU_U_MAX: return fmax_nan(a, b);
  case NPU_U_MIN: return fmin_nan(a, b);
  case NPU_U_CMPGT: return a > b ? 1.f : 0.f;
  case NPU_U_CMPEQ: return a == b ? 1.f : 0.f;
  case NPU_U_SEL: return a != 0.f ? b : c;
  case NPU_U_ABS: return fromb(bits(a) & 0x7fffffffu);
  case NPU_U_NEG: return fromb(bits(a) ^ 0x80000000u);
  case NPU_U_FLOOR: return std::floor(a);
  case NPU_U_TRUNC: return std::trunc(a);
  case NPU_U_RNE: return std::nearbyint(a);
  case NPU_U_LDEXP: return ldexp_ftz(a, b);
  case NPU_U_GETEXP: return getexp(a);
  case NPU_U_GETMANT: return getmant(a);
  case NPU_U_TBLRCP: return tblrcp(a);
  case NPU_U_TBLRSQ: return tblrsq(a);
  case NPU_U_MOV: return a;
  case NPU_U_ISNAN: return std::isnan(a) ? 1.f : 0.f;
  case NPU_U_COPYSIGN: return fromb((bits(a) & 0x7fffffffu) | (bits(b) & 0x80000000u));
  case NPU_U_RNDDT: return rnddt(a, dt2);
  default: return 0.f;
  }
}

// pairwise tree over NPU_VCHUNK lanes in index order; invalid lanes = identity
inline float tree_reduce(unsigned opc, const float *a, int valid) {
  float t[NPU_VCHUNK];
  float id = opc == NPU_U_RSUM ? 0.f : opc == NPU_U_RMUL ? 1.f : opc == NPU_U_RMAX ? -INFINITY : INFINITY;
  for (int i = 0; i < NPU_VCHUNK; i++) t[i] = i < valid ? a[i] : id;
  for (int s = 1; s < NPU_VCHUNK; s <<= 1)
    for (int i = 0; i < NPU_VCHUNK; i += 2 * s) {
      float x = t[i], y = t[i + s];
      t[i] = canon(opc == NPU_U_RSUM ? x + y : opc == NPU_U_RMUL ? x * y : opc == NPU_U_RMAX ? fmax_nan(x, y) : fmin_nan(x, y));
    }
  return t[0];
}
inline float combine(unsigned opc, float s, float t) {
  return canon(opc == NPU_U_RSUM ? s + t : opc == NPU_U_RMUL ? s * t : opc == NPU_U_RMAX ? fmax_nan(s, t) : fmin_nan(s, t));
}
// l (earlier indices) is kept on ties; NaN counts as the extreme value
inline bool arg_better(bool mx, float l, float r) {
  if (std::isnan(l)) return true;
  if (std::isnan(r)) return false;
  return mx ? l >= r : l <= r;
}
inline void tree_arg(bool mx, const float *a, int valid, float base, float *ov, float *oi) {
  float v[NPU_VCHUNK], ix[NPU_VCHUNK];
  for (int i = 0; i < NPU_VCHUNK; i++) { v[i] = i < valid ? a[i] : (mx ? -INFINITY : INFINITY); ix[i] = base + i; }
  for (int s = 1; s < NPU_VCHUNK; s <<= 1)
    for (int i = 0; i < NPU_VCHUNK; i += 2 * s)
      if (!arg_better(mx, v[i], v[i + s])) { v[i] = v[i + s]; ix[i] = ix[i + s]; }
  *ov = v[0];
  *oi = ix[0];
}

}  // namespace vxu
}  // namespace npu
