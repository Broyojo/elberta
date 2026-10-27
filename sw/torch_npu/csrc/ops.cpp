// Native NPU kernels for ATen operators.  Each wrapper checks whether the case
// maps onto the NPU (dtypes, layouts, ranges); if not, it defers to the
// zero-copy CPU fallback for the same op, so results are always produced.
#include <ATen/ExpandUtils.h>
#include <ATen/WrapDimUtils.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/Resize.h>
#include <ATen/native/transformers/attention.h>
#include <ATen/ops/_scaled_dot_product_attention_math.h>

#include <cmath>
#include <limits>

#include <map>
#include <mutex>

#include "common.h"

namespace tnpu {
namespace {

using at::Tensor;

inline bool is_float(at::ScalarType t) { return t == at::kFloat || t == at::kBFloat16 || t == at::kHalf; }
inline bool float_npu(const Tensor &t) { return is_npu(t) && is_float(t.scalar_type()) && !t.is_conj() && !t.is_neg(); }
// CPU 0-dim tensor (wrapped Python number or scalar tensor) usable as a broadcast constant
inline bool cpu_scalar(const Tensor &t) {
  return t.defined() && t.device().is_cpu() && t.dim() == 0 && !t.is_complex() && t.layout() == at::kStrided;
}
inline npuk::TV out_tv(const Tensor &t) {
  npuk::TV v = to_tv(t);
  return v;
}

// true if a and b share memory but are not the very same view
bool partial_overlap(const Tensor &a, const Tensor &b) {
  if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return false;
  if (!a.storage().is_alias_of(b.storage()) && a.storage().data() != b.storage().data()) return false;
  if (a.data_ptr() == b.data_ptr() && a.sizes().equals(b.sizes()) && a.strides().equals(b.strides()) &&
      a.element_size() == b.element_size())
    return false;
  // conservative byte-range intersection
  auto range = [](const Tensor &t) {
    int64_t lo = 0, hi = 0;
    for (int64_t i = 0; i < t.dim(); i++) hi += (t.size(i) - 1) * t.stride(i);
    const char *p = static_cast<const char *>(t.const_data_ptr());
    return std::make_pair(p + lo * t.element_size(), p + (hi + 1) * t.element_size());
  };
  auto ra = range(a), rb = range(b);
  return ra.first < rb.second && rb.first < ra.second;
}

float scalar_as(const Tensor &t, at::ScalarType round_to) {
  // value of a CPU 0-dim tensor rounded the way PyTorch would see it in `round_to`
  if (round_to == at::kBFloat16 || round_to == at::kHalf)
    return t.to(round_to).to(at::kFloat).item<float>();
  return (float)t.item<double>();
}

npuk::TV operand(npurt::Cmd &c, const Tensor &t, at::IntArrayRef shape, const npuk::TV &dst, at::ScalarType round_to) {
  if (!is_npu(t)) {
    float f = scalar_as(t, round_to);
    return npuk::tv_scalar(c.konst(f), NPU_DT_F32, dst);
  }
  return to_tv_bcast(t, shape);
}

bool vec_loadable(const Tensor &t) {
  if (cpu_scalar(t)) return true;
  if (!is_npu(t) || t.is_conj() || t.is_neg() || t.is_complex()) return false;
  int dt = npu_dt(t.scalar_type());
  return dt != NPU_DT_NONE && dt != NPU_DT_I4;
}

// ---------------------------------------------------------- binary ops ----
enum Bin { B_ADD, B_SUB, B_MUL, B_DIV, B_MAX, B_MIN, B_RSUB, B_GT, B_LT, B_GE, B_LE, B_EQ, B_NE };
inline bool is_cmp(Bin k) { return k >= B_GT; }
enum Mode { FUNC, INPLACE, OUT };

// returns false if not handled natively (caller falls back)
bool binary(const char *name, Bin k, const Tensor &a, const Tensor &b, double alpha, Tensor &o, Mode mode) {
  if (!native_enabled(name)) return false;
  if (!vec_loadable(a) || !vec_loadable(b)) return false;
  if (!is_npu(a) && !is_npu(b)) return false;
  at::ScalarType common = at::result_type(a, b);
  if (is_cmp(k)) {
    if (!(is_float(common) || common == at::kBool || common == at::kByte || common == at::kChar)) return false;
  } else if (!is_float(common)) {
    return false;
  }
  at::ScalarType rtype = is_cmp(k) ? at::kBool : common;
  std::vector<int64_t> shape = at::infer_size(a.sizes(), b.sizes());
  if (mode == FUNC) {
    const Tensor &ref = is_npu(a) ? a : b;
    o = at::empty(shape, ref.options().dtype(rtype));
  } else {
    if (!is_npu(o)) return false;
    if (!at::canCast(rtype, o.scalar_type())) return false;
    if (mode == INPLACE && !o.sizes().equals(shape)) return false;
    if (mode == OUT) {
      if (partial_overlap(o, a) || partial_overlap(o, b)) return false;
      at::native::resize_output(o, shape);
    }
    if (npu_dt(o.scalar_type()) == NPU_DT_NONE) return false;
    if (!is_cmp(k) && !is_float(o.scalar_type())) return false;
    if (o.scalar_type() == at::kBool && !is_cmp(k)) return false;
    if (partial_overlap(o, a) || partial_overlap(o, b)) return false;
  }
  if (o.numel() == 0) return true;
  npurt::Cmd c;
  npuk::TV d = out_tv(o);
  at::ScalarType rt = is_cmp(k) ? common : at::kFloat;
  npuk::TV ta = operand(c, a, shape, d, rt), tb = operand(c, b, shape, d, rt);
  bool ok = true;
  auto tmp_u8 = [&]() {
    void *p = c.scratch((size_t)std::max<int64_t>(o.numel(), 1));
    return npuk::tv_contig(p, NPU_DT_U8, (int)shape.size(), shape.data());
  };
  switch (k) {
  case B_ADD: ok = npuk::elementwise(c, NPU_V_ADD, d, &ta, &tb, nullptr, (float)alpha); break;
  case B_SUB: ok = npuk::elementwise(c, NPU_V_ADD, d, &ta, &tb, nullptr, (float)-alpha); break;
  case B_RSUB: ok = npuk::elementwise(c, NPU_V_ADD, d, &tb, &ta, nullptr, (float)-alpha); break;
  case B_MUL: ok = npuk::elementwise(c, NPU_V_MUL, d, &ta, &tb); break;
  case B_DIV: ok = npuk::elementwise(c, NPU_V_DIV, d, &ta, &tb); break;
  case B_MAX: ok = npuk::elementwise(c, NPU_V_MAX, d, &ta, &tb); break;
  case B_MIN: ok = npuk::elementwise(c, NPU_V_MIN, d, &ta, &tb); break;
  case B_GT: ok = npuk::elementwise(c, NPU_V_CMP_GT, d, &ta, &tb); break;
  case B_LT: ok = npuk::elementwise(c, NPU_V_CMP_GT, d, &tb, &ta); break;
  case B_EQ: ok = npuk::elementwise(c, NPU_V_CMP_EQ, d, &ta, &tb); break;
  case B_NE: {
    npuk::TV t = tmp_u8();
    ok = npuk::elementwise(c, NPU_V_CMP_EQ, t, &ta, &tb) &&
         npuk::elementwise(c, NPU_V_AXPBY, d, &t, nullptr, nullptr, -1.f, 1.f);
    break;
  }
  case B_GE: case B_LE: {
    npuk::TV t1 = tmp_u8(), t2 = tmp_u8();
    const npuk::TV &x = k == B_GE ? ta : tb, &y = k == B_GE ? tb : ta;
    ok = npuk::elementwise(c, NPU_V_CMP_GT, t1, &x, &y) && npuk::elementwise(c, NPU_V_CMP_EQ, t2, &x, &y) &&
         npuk::elementwise(c, NPU_V_MAX, d, &t1, &t2);
    break;
  }
  }
  if (!ok) return false;
  run(name, c);
  return true;
}

#define BIN_ALPHA_OPS(NAME, KIND, OVL)                                                                         \
  Tensor NAME##_t(const Tensor &a, const Tensor &b, const at::Scalar &alpha) {                                \
    Tensor o;                                                                                                 \
    if (binary("aten::" #NAME, KIND, a, b, alpha.toDouble(), o, FUNC)) return o;                              \
    return NPU_FALLBACK(NAME##_##OVL, a, b, alpha);                                                           \
  }                                                                                                           \
  Tensor &NAME##__t(Tensor &a, const Tensor &b, const at::Scalar &alpha) {                                    \
    if (binary("aten::" #NAME "_", KIND, a, b, alpha.toDouble(), a, INPLACE)) return a;                       \
    return NPU_FALLBACK(NAME##__##OVL, a, b, alpha);                                                          \
  }                                                                                                           \
  Tensor &NAME##_out(const Tensor &a, const Tensor &b, const at::Scalar &alpha, Tensor &out) {                \
    if (binary("aten::" #NAME ".out", KIND, a, b, alpha.toDouble(), out, OUT)) return out;                    \
    return NPU_FALLBACK(NAME##_out, a, b, alpha, out);                                                        \
  }
BIN_ALPHA_OPS(add, B_ADD, Tensor)
BIN_ALPHA_OPS(sub, B_SUB, Tensor)

Tensor rsub_t(const Tensor &a, const Tensor &b, const at::Scalar &alpha) {
  Tensor o;
  if (binary("aten::rsub", B_RSUB, a, b, alpha.toDouble(), o, FUNC)) return o;
  return NPU_FALLBACK(rsub_Tensor, a, b, alpha);
}

#define BIN_OPS(NAME, KIND, OVL, OUTOVL)                                                         \
  Tensor NAME##_t(const Tensor &a, const Tensor &b) {                                           \
    Tensor o;                                                                                   \
    if (binary("aten::" #NAME, KIND, a, b, 1.0, o, FUNC)) return o;                             \
    return NPU_FALLBACK(NAME##OVL, a, b);                                                       \
  }                                                                                             \
  Tensor &NAME##__t(Tensor &a, const Tensor &b) {                                               \
    if (binary("aten::" #NAME "_", KIND, a, b, 1.0, a, INPLACE)) return a;                      \
    return NPU_FALLBACK(NAME##_##OVL, a, b);                                                    \
  }                                                                                             \
  Tensor &NAME##_out(const Tensor &a, const Tensor &b, Tensor &out) {                           \
    if (binary("aten::" #NAME ".out", KIND, a, b, 1.0, out, OUT)) return out;                   \
    return NPU_FALLBACK(NAME##OUTOVL, a, b, out);                                               \
  }
BIN_OPS(mul, B_MUL, _Tensor, _out)
BIN_OPS(div, B_DIV, _Tensor, _out)
BIN_OPS(gt, B_GT, _Tensor, _Tensor_out)
BIN_OPS(lt, B_LT, _Tensor, _Tensor_out)
BIN_OPS(ge, B_GE, _Tensor, _Tensor_out)
BIN_OPS(le, B_LE, _Tensor, _Tensor_out)
BIN_OPS(eq, B_EQ, _Tensor, _Tensor_out)
BIN_OPS(ne, B_NE, _Tensor, _Tensor_out)

Tensor maximum_t(const Tensor &a, const Tensor &b) {
  Tensor o;
  if (binary("aten::maximum", B_MAX, a, b, 1.0, o, FUNC)) return o;
  return NPU_FALLBACK(maximum, a, b);
}
Tensor minimum_t(const Tensor &a, const Tensor &b) {
  Tensor o;
  if (binary("aten::minimum", B_MIN, a, b, 1.0, o, FUNC)) return o;
  return NPU_FALLBACK(minimum, a, b);
}

// comparisons with a Scalar
#define CMP_SCALAR(NAME, KIND)                                                                   \
  Tensor NAME##_s(const Tensor &a, const at::Scalar &s) {                                       \
    Tensor o;                                                                                   \
    if (!s.isComplex()) {                                                                       \
      Tensor b = at::scalar_tensor(s, at::TensorOptions().dtype(s.type()));                     \
      b.unsafeGetTensorImpl()->set_wrapped_number(true);                                        \
      if (binary("aten::" #NAME ".Scalar", KIND, a, b, 1.0, o, FUNC)) return o;                 \
    }                                                                                           \
    return NPU_FALLBACK(NAME##_Scalar, a, s);                                                   \
  }
CMP_SCALAR(gt, B_GT)
CMP_SCALAR(lt, B_LT)
CMP_SCALAR(ge, B_GE)
CMP_SCALAR(le, B_LE)
CMP_SCALAR(eq, B_EQ)
CMP_SCALAR(ne, B_NE)

// ------------------------------------------------------- where / masks ----
Tensor where_self(const Tensor &cond, const Tensor &a, const Tensor &b) {
  if (native_enabled("aten::where") && is_npu(cond) && cond.scalar_type() == at::kBool && vec_loadable(a) &&
      vec_loadable(b) && (is_npu(a) || is_npu(b))) {
    at::ScalarType rt = at::result_type(a, b);
    if (npuk::vec_exact_dt(npu_dt(rt)) && rt != at::kBool) {
      auto shape = at::infer_size(at::infer_size(cond.sizes(), a.sizes()), b.sizes());
      Tensor o = at::empty(shape, cond.options().dtype(rt));
      npurt::Cmd c;
      npuk::TV d = to_tv(o);
      npuk::TV tc = to_tv_bcast(cond, shape);
      npuk::TV ta = operand(c, a, shape, d, rt), tb = operand(c, b, shape, d, rt);
      if (o.numel() == 0) return o;
      if (npuk::elementwise(c, NPU_V_WHERE, d, &tc, &ta, &tb)) {
        run("aten::where", c);
        return o;
      }
    }
  }
  return NPU_FALLBACK(where_self, cond, a, b);
}

bool masked_fill_native(Tensor &self, const Tensor &mask, float v) {
  if (!native_enabled("aten::masked_fill_")) return false;
  if (!is_npu(self) || !is_npu(mask) || mask.scalar_type() != at::kBool) return false;
  int dt = npu_dt(self.scalar_type());
  if (!npuk::vec_exact_dt(dt) || self.scalar_type() == at::kBool) return false;
  if (!at::is_expandable_to(mask.sizes(), self.sizes())) return false;
  if (partial_overlap(self, mask)) return false;
  if (self.numel() == 0) return true;
  npurt::Cmd c;
  npuk::TV d = to_tv(self), m = to_tv_bcast(mask, self.sizes());
  npuk::TV val = npuk::tv_scalar(c.konst(v), NPU_DT_F32, d);
  if (!npuk::elementwise(c, NPU_V_WHERE, d, &m, &val, &d)) return false;
  run("aten::masked_fill_", c);
  return true;
}

float scalar_in(const at::Scalar &s, at::ScalarType t) {
  return at::scalar_tensor(s, at::TensorOptions().dtype(t)).to(at::kFloat).item<float>();
}

Tensor &masked_fill_s(Tensor &self, const Tensor &mask, const at::Scalar &value) {
  if (!value.isComplex() && is_float(self.scalar_type()) && masked_fill_native(self, mask, scalar_in(value, self.scalar_type())))
    return self;
  return NPU_FALLBACK(masked_fill__Scalar, self, mask, value);
}
Tensor &masked_fill_t(Tensor &self, const Tensor &mask, const Tensor &value) {
  if (value.dim() == 0 && !value.is_complex() && is_float(self.scalar_type()) &&
      masked_fill_native(self, mask, scalar_in(value.item(), self.scalar_type())))
    return self;
  return NPU_FALLBACK(masked_fill__Tensor, self, mask, value);
}

// ------------------------------------------------------------ unary ops ---
bool unary(const char *name, unsigned fn, const Tensor &self, Tensor &o, Mode mode, float imm0 = 0.f, float imm1 = 0.f) {
  if (!native_enabled(name)) return false;
  if (!float_npu(self)) return false;
  if (mode == FUNC) o = at::empty_like(self);
  else if (mode == OUT) {
    if (!is_npu(o) || !is_float(o.scalar_type()) || partial_overlap(o, self)) return false;
    at::native::resize_output(o, self.sizes());
  }
  if (o.numel() == 0) return true;
  npurt::Cmd c;
  npuk::TV d = to_tv(o), s = to_tv(self);
  if (!npuk::elementwise(c, fn, d, &s, nullptr, nullptr, imm0, imm1)) return false;
  run(name, c);
  return true;
}

#define UNARY_OPS(NAME, FN)                                                       \
  Tensor NAME##_f(const Tensor &a) {                                             \
    Tensor o;                                                                    \
    if (unary("aten::" #NAME, FN, a, o, FUNC)) return o;                         \
    return NPU_FALLBACK(NAME, a);                                                \
  }                                                                              \
  Tensor &NAME##_i(Tensor &a) {                                                  \
    if (unary("aten::" #NAME "_", FN, a, a, INPLACE)) return a;                  \
    return NPU_FALLBACK(NAME##_, a);                                             \
  }                                                                              \
  Tensor &NAME##_o(const Tensor &a, Tensor &out) {                               \
    if (unary("aten::" #NAME ".out", FN, a, out, OUT)) return out;               \
    return NPU_FALLBACK(NAME##_out, a, out);                                     \
  }
UNARY_OPS(exp, NPU_V_EXP)
UNARY_OPS(log, NPU_V_LOG)
UNARY_OPS(sqrt, NPU_V_SQRT)
UNARY_OPS(rsqrt, NPU_V_RSQRT)
UNARY_OPS(reciprocal, NPU_V_RECIP)
UNARY_OPS(tanh, NPU_V_TANH)
UNARY_OPS(sigmoid, NPU_V_SIGMOID)
UNARY_OPS(silu, NPU_V_SILU)
UNARY_OPS(abs, NPU_V_ABS)
UNARY_OPS(neg, NPU_V_NEG)
UNARY_OPS(sin, NPU_V_SIN)
UNARY_OPS(cos, NPU_V_COS)
UNARY_OPS(erf, NPU_V_ERF)
UNARY_OPS(floor, NPU_V_FLOOR)
UNARY_OPS(trunc, NPU_V_TRUNC)

Tensor relu_f(const Tensor &a) {
  Tensor o;
  if (unary("aten::relu", NPU_V_RELU, a, o, FUNC)) return o;
  return NPU_FALLBACK(relu, a);
}
Tensor &relu_i(Tensor &a) {
  if (unary("aten::relu_", NPU_V_RELU, a, a, INPLACE)) return a;
  return NPU_FALLBACK(relu_, a);
}

unsigned gelu_fn(c10::string_view approx) { return approx == "tanh" ? NPU_V_GELU_TANH : NPU_V_GELU; }
Tensor gelu_f(const Tensor &a, c10::string_view approx) {
  Tensor o;
  if ((approx == "none" || approx == "tanh") && unary("aten::gelu", gelu_fn(approx), a, o, FUNC)) return o;
  return NPU_FALLBACK(gelu, a, approx);
}
Tensor &gelu_i(Tensor &a, c10::string_view approx) {
  if ((approx == "none" || approx == "tanh") && unary("aten::gelu_", gelu_fn(approx), a, a, INPLACE)) return a;
  return NPU_FALLBACK(gelu_, a, approx);
}
Tensor &gelu_o(const Tensor &a, c10::string_view approx, Tensor &out) {
  if ((approx == "none" || approx == "tanh") && unary("aten::gelu.out", gelu_fn(approx), a, out, OUT)) return out;
  return NPU_FALLBACK(gelu_out, a, approx, out);
}

Tensor softplus_f(const Tensor &a, const at::Scalar &beta, const at::Scalar &threshold) {
  Tensor o;
  if (beta.toDouble() == 1.0 && threshold.toDouble() == 20.0 && unary("aten::softplus", NPU_V_SOFTPLUS, a, o, FUNC)) return o;
  return NPU_FALLBACK(softplus, a, beta, threshold);
}

// clamp family
bool clamp_native(const char *name, const Tensor &self, Tensor &o, Mode mode, std::optional<double> lo,
                  std::optional<double> hi) {
  if (!native_enabled(name) || !float_npu(self)) return false;
  if (mode == FUNC) o = at::empty_like(self);
  else if (mode == OUT) {
    if (!is_npu(o) || o.scalar_type() != self.scalar_type() || partial_overlap(o, self)) return false;
    at::native::resize_output(o, self.sizes());
  }
  if (o.numel() == 0) return true;
  if (!lo && !hi) return false;
  npurt::Cmd c;
  npuk::TV d = to_tv(o), s = to_tv(self);
  bool ok = true;
  const npuk::TV *src = &s;
  if (lo) {
    npuk::TV k = npuk::tv_scalar(c.konst((float)*lo), NPU_DT_F32, d);
    ok = npuk::elementwise(c, NPU_V_MAX, d, src, &k);
    src = &d;
  }
  if (ok && hi) {
    npuk::TV k = npuk::tv_scalar(c.konst((float)*hi), NPU_DT_F32, d);
    ok = npuk::elementwise(c, NPU_V_MIN, d, src, &k);
  }
  if (!ok) return false;
  run(name, c);
  return true;
}
std::optional<double> opt_d(const std::optional<at::Scalar> &s) {
  if (!s || s->isComplex()) return std::nullopt;
  return s->toDouble();
}
Tensor clamp_f(const Tensor &a, const std::optional<at::Scalar> &lo, const std::optional<at::Scalar> &hi) {
  Tensor o;
  if (clamp_native("aten::clamp", a, o, FUNC, opt_d(lo), opt_d(hi))) return o;
  return NPU_FALLBACK(clamp, a, lo, hi);
}
Tensor &clamp_i(Tensor &a, const std::optional<at::Scalar> &lo, const std::optional<at::Scalar> &hi) {
  if (clamp_native("aten::clamp_", a, a, INPLACE, opt_d(lo), opt_d(hi))) return a;
  return NPU_FALLBACK(clamp_, a, lo, hi);
}
Tensor clamp_min_f(const Tensor &a, const at::Scalar &lo) {
  Tensor o;
  if (!lo.isComplex() && clamp_native("aten::clamp_min", a, o, FUNC, lo.toDouble(), std::nullopt)) return o;
  return NPU_FALLBACK(clamp_min, a, lo);
}
Tensor clamp_max_f(const Tensor &a, const at::Scalar &hi) {
  Tensor o;
  if (!hi.isComplex() && clamp_native("aten::clamp_max", a, o, FUNC, std::nullopt, hi.toDouble())) return o;
  return NPU_FALLBACK(clamp_max, a, hi);
}

// pow(Tensor, Scalar) for the exponents the VXU library covers exactly
bool pow_native(const char *name, const Tensor &self, double e, Tensor &o, Mode mode) {
  if (!native_enabled(name) || !float_npu(self)) return false;
  if (mode == FUNC) o = at::empty_like(self);
  else if (mode == OUT) {
    if (!is_npu(o) || o.scalar_type() != self.scalar_type() || partial_overlap(o, self)) return false;
    at::native::resize_output(o, self.sizes());
  }
  if (o.numel() == 0) return true;
  npurt::Cmd c;
  npuk::TV d = to_tv(o), s = to_tv(self);
  bool ok;
  if (e == 2.0) ok = npuk::elementwise(c, NPU_V_MUL, d, &s, &s);
  else if (e == 1.0) ok = npuk::elementwise(c, NPU_V_COPY, d, &s);
  else if (e == 0.5) ok = npuk::elementwise(c, NPU_V_SQRT, d, &s);
  else if (e == -0.5) ok = npuk::elementwise(c, NPU_V_RSQRT, d, &s);
  else if (e == -1.0) ok = npuk::elementwise(c, NPU_V_RECIP, d, &s);
  else if (e == 0.0) {
    npuk::TV k = npuk::tv_scalar(c.konst(1.f), NPU_DT_F32, d);
    ok = npuk::elementwise(c, NPU_V_COPY, d, &k);
  } else if (e == 3.0) {
    void *p = c.scratch((size_t)self.numel() * 4);
    npuk::TV t = npuk::tv_contig(p, NPU_DT_F32, d.nd, d.sz);
    ok = npuk::elementwise(c, NPU_V_MUL, t, &s, &s) && npuk::elementwise(c, NPU_V_MUL, d, &t, &s);
  } else return false;
  if (!ok) return false;
  run(name, c);
  return true;
}
Tensor pow_ts(const Tensor &a, const at::Scalar &e) {
  Tensor o;
  if (!e.isComplex() && at::result_type(a, e) == a.scalar_type() && pow_native("aten::pow", a, e.toDouble(), o, FUNC))
    return o;
  return NPU_FALLBACK(pow_Tensor_Scalar, a, e);
}
Tensor &pow_ts_i(Tensor &a, const at::Scalar &e) {
  if (!e.isComplex() && pow_native("aten::pow_", a, e.toDouble(), a, INPLACE)) return a;
  return NPU_FALLBACK(pow__Scalar, a, e);
}

// ----------------------------------------------------------- reductions ---
struct RedSpec {
  uint64_t mask = 0;
  std::vector<int64_t> kshape, oshape;  // keepdim shape, output shape
  int64_t n = 1;                        // number of reduced elements
};
RedSpec red_spec(const Tensor &self, at::OptionalIntArrayRef dim, bool keepdim) {
  RedSpec r;
  int64_t nd = self.dim();
  if (!dim || dim->empty()) {
    for (int64_t i = 0; i < nd; i++) r.mask |= 1ull << i;
  } else {
    for (int64_t d : *dim) r.mask |= 1ull << at::maybe_wrap_dim(d, nd);
  }
  for (int64_t i = 0; i < nd; i++) {
    bool red = (r.mask >> i) & 1;
    r.kshape.push_back(red ? 1 : self.size(i));
    if (red) r.n *= self.size(i);
    if (!red || keepdim) r.oshape.push_back(red ? 1 : self.size(i));
  }
  return r;
}

bool reduce_native(const char *name, unsigned fn, const Tensor &self, const RedSpec &r, const Tensor &out, float imm0,
                   npurt::Cmd &c) {
  if (self.numel() == 0) return false;
  npuk::TV s = to_tv(self);
  npuk::TV d = to_tv(out.view(r.kshape));
  if (out.scalar_type() == at::kLong) d.dt = NPU_DT_I64;
  return npuk::reduce(c, fn, d, s, r.mask, imm0);
}

// A sum over one dim that is not the innermost, of a contiguous tensor ([P, R, Q], reducing R): the row reduction
// would first permute R innermost, a copy at column stride Q that the VXU (columns at stride 0 / 1) runs one element
// per row.  As a GEMM instead: [P, 1, Q] = ones[1, R] x [P, R, Q] (B in K x N layout, rows contiguous), accumulated
// in fp32 and rounded once (HF's recurrent gated delta rule sums the [Dk, Dv] state over Dk every token).
bool sum_inner_gemm(const Tensor &self, const RedSpec &r, at::ScalarType ot, double scale, Tensor &o) {
  if (!float_npu(self) || !is_float(ot) || !self.is_contiguous() || __builtin_popcountll(r.mask) != 1) return false;
  const int64_t d = __builtin_ctzll(r.mask), nd = self.dim();
  if (d >= nd - 1) return false;
  int64_t P = 1, Q = 1;
  for (int64_t i = 0; i < d; i++) P *= self.size(i);
  for (int64_t i = d + 1; i < nd; i++) Q *= self.size(i);
  const int64_t R = self.size(d);
  if (R < 2 || Q < 16) return false;
  const Tensor xf = self.scalar_type() == at::kFloat ? self : self.to(at::kFloat);
  Tensor ones = at::full({1, R}, scale, xf.options());
  Tensor y = at::matmul(ones, xf.view({P, R, Q}));  // [P, 1, Q]
  o = y.view(r.oshape);
  if (ot != at::kFloat) o = o.to(ot);
  return true;
}

Tensor sum_dim(const Tensor &self, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dtype) {
  at::ScalarType ot = dtype.value_or(self.scalar_type());
  if (native_enabled("aten::sum") && float_npu(self) && is_float(ot) && self.numel() > 0) {
    RedSpec r = red_spec(self, dim, keepdim);
    Tensor og;
    if (sum_inner_gemm(self, r, ot, 1.0, og)) return og;
    Tensor o = at::empty(r.oshape, self.options().dtype(ot));
    npurt::Cmd c;
    if (reduce_native("aten::sum", NPU_V_RSUM, self, r, o, 1.f, c)) {
      run("aten::sum", c);
      return o;
    }
  }
  return NPU_FALLBACK(sum_dim_IntList, self, dim, keepdim, dtype);
}

Tensor mean_dim(const Tensor &self, at::OptionalIntArrayRef dim, bool keepdim, std::optional<at::ScalarType> dtype) {
  at::ScalarType ot = dtype.value_or(self.scalar_type());
  if (native_enabled("aten::mean") && float_npu(self) && is_float(ot) && self.numel() > 0) {
    RedSpec r = red_spec(self, dim, keepdim);
    Tensor og;
    if (r.n > 0 && sum_inner_gemm(self, r, ot, 1.0 / (double)r.n, og)) return og;
    Tensor o = at::empty(r.oshape, self.options().dtype(ot));
    npurt::Cmd c;
    if (r.n > 0 && reduce_native("aten::mean", NPU_V_RSUM, self, r, o, (float)(1.0 / (double)r.n), c)) {
      run("aten::mean", c);
      return o;
    }
  }
  return NPU_FALLBACK(mean_dim, self, dim, keepdim, dtype);
}

#define AMAX_OP(NAME, FN)                                                                \
  Tensor NAME##_f(const Tensor &self, at::IntArrayRef dim, bool keepdim) {              \
    if (native_enabled("aten::" #NAME) && float_npu(self) && self.numel() > 0) {        \
      RedSpec r = red_spec(self, dim, keepdim);                                         \
      Tensor o = at::empty(r.oshape, self.options());                                   \
      npurt::Cmd c;                                                                     \
      if (reduce_native("aten::" #NAME, FN, self, r, o, 0.f, c)) {                      \
        run("aten::" #NAME, c);                                                         \
        return o;                                                                       \
      }                                                                                 \
    }                                                                                   \
    return NPU_FALLBACK(NAME, self, dim, keepdim);                                      \
  }
AMAX_OP(amax, NPU_V_RMAX)
AMAX_OP(amin, NPU_V_RMIN)

#define MAXDIM_OP(NAME, FNV, FNI)                                                                         \
  std::tuple<Tensor, Tensor> NAME##_dim(const Tensor &self, int64_t dim, bool keepdim) {                 \
    if (native_enabled("aten::" #NAME ".dim") && float_npu(self) && self.numel() > 0) {                  \
      int64_t dd[1] = {dim};                                                                             \
      RedSpec r = red_spec(self, at::IntArrayRef(dd, 1), keepdim);                                       \
      Tensor v = at::empty(r.oshape, self.options());                                                    \
      Tensor i = at::empty(r.oshape, self.options().dtype(at::kLong));                                   \
      npurt::Cmd c;                                                                                      \
      if (reduce_native("aten::" #NAME ".dim", FNV, self, r, v, 0.f, c) &&                               \
          reduce_native("aten::" #NAME ".dim", FNI, self, r, i, 0.f, c)) {                               \
        run("aten::" #NAME ".dim", c);                                                                   \
        return {v, i};                                                                                   \
      }                                                                                                  \
    }                                                                                                    \
    return NPU_FALLBACK(NAME##_dim, self, dim, keepdim);                                                 \
  }                                                                                                      \
  Tensor NAME##_all(const Tensor &self) {                                                                \
    if (native_enabled("aten::" #NAME) && float_npu(self) && self.numel() > 0) {                         \
      RedSpec r = red_spec(self, std::nullopt, false);                                                   \
      Tensor v = at::empty({}, self.options());                                                          \
      npurt::Cmd c;                                                                                      \
      if (reduce_native("aten::" #NAME, FNV, self, r, v, 0.f, c)) {                                      \
        run("aten::" #NAME, c);                                                                          \
        return v;                                                                                        \
      }                                                                                                  \
    }                                                                                                    \
    return NPU_FALLBACK(NAME, self);                                                                     \
  }
MAXDIM_OP(max, NPU_V_RMAX, NPU_V_RARGMAX)
MAXDIM_OP(min, NPU_V_RMIN, NPU_V_RARGMIN)

#define ARGMAX_OP(NAME, FN)                                                                   \
  Tensor NAME##_f(const Tensor &self, std::optional<int64_t> dim, bool keepdim) {            \
    if (native_enabled("aten::" #NAME) && float_npu(self) && self.numel() > 0) {             \
      RedSpec r;                                                                             \
      if (dim) {                                                                             \
        int64_t dd[1] = {*dim};                                                              \
        r = red_spec(self, at::IntArrayRef(dd, 1), keepdim);                                 \
      } else {                                                                               \
        r = red_spec(self, std::nullopt, keepdim);                                           \
      }                                                                                      \
      Tensor i = at::empty(r.oshape, self.options().dtype(at::kLong));                       \
      npurt::Cmd c;                                                                          \
      if (reduce_native("aten::" #NAME, FN, self, r, i, 0.f, c)) {                           \
        run("aten::" #NAME, c);                                                              \
        return i;                                                                            \
      }                                                                                      \
    }                                                                                        \
    return NPU_FALLBACK(NAME, self, dim, keepdim);                                           \
  }
ARGMAX_OP(argmax, NPU_V_RARGMAX)
ARGMAX_OP(argmin, NPU_V_RARGMIN)

// var / std (two-pass: mean, centred sum of squares), vector norms, prod, cumsum
bool var_native(const char *name, const Tensor &self, at::OptionalIntArrayRef dim, double correction, bool keepdim,
                bool take_sqrt, Tensor &out) {
  if (!native_enabled(name) || !float_npu(self) || self.numel() == 0) return false;
  RedSpec r = red_spec(self, dim, keepdim);
  double denom = (double)r.n - correction;
  if (denom <= 0) return false;
  out = at::empty(r.oshape, self.options());
  Tensor mean = at::empty(r.kshape, self.options().dtype(at::kFloat));
  Tensor diff = at::empty(self.sizes(), self.options().dtype(at::kFloat));
  Tensor ss = at::empty(r.kshape, self.options().dtype(at::kFloat));
  npurt::Cmd c;
  npuk::TV xs = to_tv(self), dv = to_tv(diff), mb = to_tv_bcast(mean, self.sizes());
  npuk::TV o = to_tv(out.view(r.kshape)), sv = to_tv(ss);
  if (!npuk::reduce(c, NPU_V_RSUM, to_tv(mean), xs, r.mask, (float)(1.0 / (double)r.n))) return false;
  if (!npuk::elementwise(c, NPU_V_ADD, dv, &xs, &mb, nullptr, -1.f)) return false;
  if (!npuk::reduce(c, NPU_V_RSUMSQ, sv, dv, r.mask)) return false;
  if (take_sqrt) {
    if (!npuk::elementwise(c, NPU_V_AXPBY, sv, &sv, nullptr, nullptr, (float)(1.0 / denom), 0.f)) return false;
    if (!npuk::elementwise(c, NPU_V_SQRT, o, &sv)) return false;
  } else if (!npuk::elementwise(c, NPU_V_AXPBY, o, &sv, nullptr, nullptr, (float)(1.0 / denom), 0.f)) return false;
  run(name, c);
  return true;
}
Tensor var_corr(const Tensor &self, at::OptionalIntArrayRef dim, const std::optional<at::Scalar> &correction, bool keepdim) {
  Tensor o;
  double corr = correction ? correction->toDouble() : 1.0;
  if (var_native("aten::var", self, dim, corr, keepdim, false, o)) return o;
  return NPU_FALLBACK(var_correction, self, dim, correction, keepdim);
}
Tensor std_corr(const Tensor &self, at::OptionalIntArrayRef dim, const std::optional<at::Scalar> &correction, bool keepdim) {
  Tensor o;
  double corr = correction ? correction->toDouble() : 1.0;
  if (var_native("aten::std", self, dim, corr, keepdim, true, o)) return o;
  return NPU_FALLBACK(std_correction, self, dim, correction, keepdim);
}

Tensor vector_norm(const Tensor &self, const at::Scalar &ord, at::OptionalIntArrayRef dim, bool keepdim,
                   std::optional<at::ScalarType> dtype) {
  double p = ord.isComplex() ? -1 : ord.toDouble();
  at::ScalarType ot = dtype.value_or(self.scalar_type());
  if (native_enabled("aten::linalg_vector_norm") && float_npu(self) && is_float(ot) && self.numel() > 0 &&
      (p == 2.0 || p == 1.0 || std::isinf(p) && p > 0)) {
    RedSpec r = red_spec(self, dim, keepdim);
    Tensor out = at::empty(r.oshape, self.options().dtype(ot));
    Tensor tmp = at::empty(r.kshape, self.options().dtype(at::kFloat));
    npurt::Cmd c;
    npuk::TV xs = to_tv(self), tv = to_tv(tmp), o = to_tv(out.view(r.kshape));
    bool ok;
    Tensor ab;  // must outlive the command buffer (the NPU reads it at submit time)
    if (p == 2.0) ok = npuk::reduce(c, NPU_V_RSUMSQ, tv, xs, r.mask) && npuk::elementwise(c, NPU_V_SQRT, o, &tv);
    else {
      ab = at::empty(self.sizes(), self.options().dtype(at::kFloat));
      npuk::TV av = to_tv(ab);
      ok = npuk::elementwise(c, NPU_V_ABS, av, &xs) && npuk::reduce(c, p == 1.0 ? NPU_V_RSUM : NPU_V_RMAX, o, av, r.mask);
    }
    if (ok) {
      run("aten::linalg_vector_norm", c);
      return out;
    }
  }
  return NPU_FALLBACK(linalg_vector_norm, self, ord, dim, keepdim, dtype);
}

Tensor prod_dim(const Tensor &self, int64_t dim, bool keepdim, std::optional<at::ScalarType> dtype) {
  at::ScalarType ot = dtype.value_or(self.scalar_type());
  if (native_enabled("aten::prod") && float_npu(self) && is_float(ot) && self.numel() > 0) {
    int64_t dd[1] = {dim};
    RedSpec r = red_spec(self, at::IntArrayRef(dd, 1), keepdim);
    Tensor o = at::empty(r.oshape, self.options().dtype(ot));
    npurt::Cmd c;
    if (reduce_native("aten::prod", NPU_V_RPROD, self, r, o, 0.f, c)) {
      run("aten::prod", c);
      return o;
    }
  }
  return NPU_FALLBACK(prod_dim_int, self, dim, keepdim, dtype);
}

Tensor cumsum_f(const Tensor &self, int64_t dim, std::optional<at::ScalarType> dtype) {
  at::ScalarType ot = dtype.value_or(self.scalar_type());
  if (native_enabled("aten::cumsum") && float_npu(self) && is_float(ot) && self.dim() > 0) {
    int64_t d = at::maybe_wrap_dim(dim, self.dim());
    Tensor o = at::empty(self.sizes(), self.options().dtype(ot));
    if (o.numel() == 0) return o;
    npurt::Cmd c;
    if (npuk::cumsum(c, to_tv(o), to_tv(self), (int)d)) {
      run("aten::cumsum", c);
      return o;
    }
  }
  return NPU_FALLBACK(cumsum, self, dim, dtype);
}

// ------------------------------------------------------- softmax / norms --
Tensor softmax_impl(const char *name, bool log, const Tensor &self, int64_t dim, bool half_to_float) {
  if (native_enabled(name) && float_npu(self) && self.dim() > 0) {
    at::ScalarType ot = half_to_float ? at::kFloat : self.scalar_type();
    int64_t d = at::maybe_wrap_dim(dim, self.dim());
    Tensor o = at::empty_like(self, self.options().dtype(ot));
    if (o.numel() == 0) return o;
    npurt::Cmd c;
    if (npuk::softmax(c, to_tv(o), to_tv(self), (int)d, log)) {
      run(name, c);
      return o;
    }
  }
  if (log) return NPU_FALLBACK(_log_softmax, self, dim, half_to_float);
  return NPU_FALLBACK(_softmax, self, dim, half_to_float);
}
Tensor softmax_f(const Tensor &self, int64_t dim, bool h2f) { return softmax_impl("aten::_softmax", false, self, dim, h2f); }
Tensor log_softmax_f(const Tensor &self, int64_t dim, bool h2f) {
  return softmax_impl("aten::_log_softmax", true, self, dim, h2f);
}

std::tuple<Tensor, Tensor, Tensor> native_layer_norm(const Tensor &input, at::IntArrayRef normalized_shape,
                                                     const std::optional<Tensor> &weight_opt,
                                                     const std::optional<Tensor> &bias_opt, double eps) {
  const Tensor w = weight_opt.value_or(Tensor()), b = bias_opt.value_or(Tensor());
  int64_t axis = input.dim() - (int64_t)normalized_shape.size();
  bool ok = native_enabled("aten::native_layer_norm") && float_npu(input) && axis >= 0 &&
            (!w.defined() || float_npu(w)) && (!b.defined() || float_npu(b));
  if (ok) {
    for (size_t i = 0; i < normalized_shape.size(); i++)
      if (input.size(axis + i) != normalized_shape[i]) ok = false;
  }
  if (ok) {
    int64_t N = 1;
    for (int64_t s : normalized_shape) N *= s;
    int64_t M = N ? input.numel() / N : 0;
    if (N > 0 && M > 0 && (!w.defined() || w.numel() == N) && (!b.defined() || b.numel() == N)) {
      Tensor x = input.contiguous();
      Tensor o = at::empty_like(x, at::MemoryFormat::Contiguous);
      bool mixed = is_float(input.scalar_type()) && input.scalar_type() != at::kFloat && w.defined() &&
                   w.scalar_type() == at::kFloat;
      at::ScalarType st = mixed ? at::kFloat : input.scalar_type();
      std::vector<int64_t> sshape(input.sizes().begin(), input.sizes().begin() + axis);
      for (size_t i = 0; i < normalized_shape.size(); i++) sshape.push_back(1);
      Tensor mean = at::empty(sshape, input.options().dtype(st));
      Tensor rstd = at::empty(sshape, input.options().dtype(st));
      Tensor wc = w.defined() ? w.contiguous().view({N}) : Tensor();
      Tensor bc = b.defined() ? b.contiguous().view({N}) : Tensor();
      npuk::TV tx = to_tv(x.view({M, N})), to = to_tv(o.view({M, N}));
      npuk::TV tm = to_tv(mean.view({M, 1})), tr = to_tv(rstd.view({M, 1}));
      npuk::TV tw, tb;
      if (wc.defined()) tw = to_tv(wc);
      if (bc.defined()) tb = to_tv(bc);
      npurt::Cmd c;
      if (npuk::layer_norm(c, to, tx, wc.defined() ? &tw : nullptr, bc.defined() ? &tb : nullptr, (float)eps, &tm, &tr)) {
        run("aten::native_layer_norm", c);
        return {o, mean, rstd};
      }
    }
  }
  return NPU_FALLBACK(native_layer_norm, input, normalized_shape, weight_opt, bias_opt, eps);
}

// ------------------------------------------------------------- matmul -----
npuk::TV tv3(const Tensor &t) {  // [M,N] -> [1,M,N] (batch stride 0)
  npuk::TV v = to_tv(t);
  if (t.dim() == 3) return v;
  npuk::TV r = v;
  r.nd = 3;
  r.sz[0] = 1; r.st[0] = 0;
  r.sz[1] = v.sz[0]; r.st[1] = v.st[0];
  r.sz[2] = v.sz[1]; r.st[2] = v.st[1];
  return r;
}

bool mm_ok(const Tensor &a, const Tensor &b) {
  return float_npu(a) && float_npu(b) && a.scalar_type() == b.scalar_type();
}

// bias handling for addmm/baddbmm: returns false if unsupported
// row bias (broadcast along M) -> fp32 [N] bias vector scaled by beta;
// otherwise beta*self is written into out and the GEMM accumulates.
bool gemm_with_bias(const char *name, npurt::Cmd &c, const Tensor &self, const Tensor &out, const npuk::TV &o3,
                    const npuk::TV &a3, const npuk::TV &b3, double beta, double alpha) {
  const int64_t N = out.size(-1);
  if (beta == 0.0 || self.numel() == 0) return npuk::matmul(c, o3, a3, b3, nullptr, (float)alpha, 0.f, false);
  if (!float_npu(self) || !at::is_expandable_to(self.sizes(), out.sizes())) return false;
  bool row = self.dim() == 1 || (self.dim() >= 2 && [&] {
               for (int64_t i = 0; i < self.dim() - 1; i++)
                 if (self.size(i) != 1) return false;
               return true;
             }());
  if (row) {
    const float *bias;
    if (self.scalar_type() == at::kFloat && beta == 1.0 && self.size(-1) == N && (N == 1 || self.stride(-1) == 1))
      bias = static_cast<const float *>(self.const_data_ptr());
    else {
      float *bb = static_cast<float *>(c.scratch((size_t)N * 4));
      npuk::TV bt = npuk::tv_contig(bb, NPU_DT_F32, {N});
      npuk::TV sv = to_tv(self);
      npuk::TV s1 = bt;  // self viewed as [N] (broadcast if its last dim is 1)
      s1.p = sv.p; s1.dt = sv.dt; s1.es = sv.es;
      s1.st[0] = self.size(-1) == 1 ? 0 : self.stride(-1);
      if (!npuk::elementwise(c, NPU_V_AXPBY, bt, &s1, nullptr, nullptr, (float)beta, 0.f)) return false;
      bias = bb;
    }
    return npuk::matmul(c, o3, a3, b3, bias, (float)alpha, 0.f, false);
  }
  // general: out = beta*self, then out += alpha*A@B
  npuk::TV ov = to_tv(out), sv = to_tv_bcast(self, out.sizes());
  if (!npuk::elementwise(c, NPU_V_AXPBY, ov, &sv, nullptr, nullptr, (float)beta, 0.f)) return false;
  return npuk::matmul(c, o3, a3, b3, nullptr, (float)alpha, 1.f, true);
}

Tensor mm_f(const Tensor &a, const Tensor &b) {
  if (native_enabled("aten::mm") && mm_ok(a, b) && a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0)) {
    Tensor o = at::empty({a.size(0), b.size(1)}, a.options());
    npurt::Cmd c;
    if (npuk::matmul(c, tv3(o), tv3(a), tv3(b), nullptr, 1.f, 0.f, false)) {
      run("aten::mm", c);
      return o;
    }
  }
  return NPU_FALLBACK(mm, a, b);
}

Tensor &mm_out(const Tensor &a, const Tensor &b, Tensor &out) {
  if (native_enabled("aten::mm.out") && mm_ok(a, b) && a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0) &&
      is_npu(out) && out.scalar_type() == a.scalar_type() && !partial_overlap(out, a) && !partial_overlap(out, b) &&
      !(out.storage().is_alias_of(a.storage()) || out.storage().is_alias_of(b.storage()))) {
    at::native::resize_output(out, {a.size(0), b.size(1)});
    npurt::Cmd c;
    if (npuk::matmul(c, tv3(out), tv3(a), tv3(b), nullptr, 1.f, 0.f, false)) {
      run("aten::mm.out", c);
      return out;
    }
  }
  return NPU_FALLBACK(mm_out, a, b, out);
}

Tensor bmm_f(const Tensor &a, const Tensor &b) {
  if (native_enabled("aten::bmm") && mm_ok(a, b) && a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0) &&
      a.size(2) == b.size(1)) {
    Tensor o = at::empty({a.size(0), a.size(1), b.size(2)}, a.options());
    npurt::Cmd c;
    if (npuk::matmul(c, to_tv(o), to_tv(a), to_tv(b), nullptr, 1.f, 0.f, false)) {
      run("aten::bmm", c);
      return o;
    }
  }
  return NPU_FALLBACK(bmm, a, b);
}

Tensor addmm_f(const Tensor &self, const Tensor &a, const Tensor &b, const at::Scalar &beta, const at::Scalar &alpha) {
  if (native_enabled("aten::addmm") && mm_ok(a, b) && a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0) &&
      self.scalar_type() == a.scalar_type() && alpha.toDouble() != 0.0 && !alpha.isComplex() && !beta.isComplex()) {
    Tensor o = at::empty({a.size(0), b.size(1)}, a.options());
    npurt::Cmd c;
    if (gemm_with_bias("aten::addmm", c, self, o, tv3(o), tv3(a), tv3(b), beta.toDouble(), alpha.toDouble())) {
      run("aten::addmm", c);
      return o;
    }
  }
  return NPU_FALLBACK(addmm, self, a, b, beta, alpha);
}

Tensor baddbmm_f(const Tensor &self, const Tensor &a, const Tensor &b, const at::Scalar &beta, const at::Scalar &alpha) {
  if (native_enabled("aten::baddbmm") && mm_ok(a, b) && a.dim() == 3 && b.dim() == 3 && a.size(0) == b.size(0) &&
      a.size(2) == b.size(1) && self.scalar_type() == a.scalar_type() && alpha.toDouble() != 0.0 && !alpha.isComplex() &&
      !beta.isComplex()) {
    Tensor o = at::empty({a.size(0), a.size(1), b.size(2)}, a.options());
    npurt::Cmd c;
    if (gemm_with_bias("aten::baddbmm", c, self, o, to_tv(o), to_tv(a), to_tv(b), beta.toDouble(), alpha.toDouble())) {
      run("aten::baddbmm", c);
      return o;
    }
  }
  return NPU_FALLBACK(baddbmm, self, a, b, beta, alpha);
}

Tensor mv_f(const Tensor &a, const Tensor &x) {
  if (native_enabled("aten::mv") && mm_ok(a, x) && a.dim() == 2 && x.dim() == 1 && a.size(1) == x.size(0)) {
    Tensor o = at::empty({a.size(0)}, a.options());
    npuk::TV a3 = tv3(a), b3, o3;
    npuk::TV xv = to_tv(x), ov = to_tv(o);
    b3 = xv; b3.nd = 3; b3.sz[0] = 1; b3.st[0] = 0; b3.sz[1] = x.size(0); b3.st[1] = x.stride(0); b3.sz[2] = 1; b3.st[2] = 1;
    o3 = ov; o3.nd = 3; o3.sz[0] = 1; o3.st[0] = 0; o3.sz[1] = a.size(0); o3.st[1] = 1; o3.sz[2] = 1; o3.st[2] = 1;
    npurt::Cmd c;
    if (npuk::matmul(c, o3, a3, b3, nullptr, 1.f, 0.f, false)) {
      run("aten::mv", c);
      return o;
    }
  }
  return NPU_FALLBACK(mv, a, x);
}

Tensor dot_f(const Tensor &a, const Tensor &b) {
  if (native_enabled("aten::dot") && mm_ok(a, b) && a.dim() == 1 && b.dim() == 1 && a.size(0) == b.size(0)) {
    Tensor o = at::empty({}, a.options());
    npuk::TV av = to_tv(a), bv = to_tv(b), ov = to_tv(o);
    npuk::TV a3 = av, b3 = bv, o3 = ov;
    a3.nd = b3.nd = o3.nd = 3;
    a3.sz[0] = 1; a3.st[0] = 0; a3.sz[1] = 1; a3.st[1] = 0; a3.sz[2] = a.size(0); a3.st[2] = a.stride(0);
    b3.sz[0] = 1; b3.st[0] = 0; b3.sz[1] = b.size(0); b3.st[1] = b.stride(0); b3.sz[2] = 1; b3.st[2] = 1;
    o3.sz[0] = o3.sz[1] = o3.sz[2] = 1; o3.st[0] = o3.st[1] = 0; o3.st[2] = 1;
    npurt::Cmd c;
    if (npuk::matmul(c, o3, a3, b3, nullptr, 1.f, 0.f, false)) {
      run("aten::dot", c);
      return o;
    }
  }
  return NPU_FALLBACK(dot, a, b);
}

// addr: out = beta*self + alpha*(v1 outer v2) with the VXU RANK1 program
// (d = imm0*s0 + s1[r]*s2[c]; alpha is folded into an fp32 copy of v1)
Tensor addr_f(const Tensor &self, const Tensor &v1, const Tensor &v2, const at::Scalar &beta, const at::Scalar &alpha) {
  if (native_enabled("aten::addr") && float_npu(self) && float_npu(v1) && float_npu(v2) && v1.dim() == 1 &&
      v2.dim() == 1 && !beta.isComplex() && !alpha.isComplex() && self.scalar_type() == v1.scalar_type() &&
      v1.scalar_type() == v2.scalar_type() && at::is_expandable_to(self.sizes(), {v1.size(0), v2.size(0)})) {
    const int64_t N = v1.size(0), M = v2.size(0);
    Tensor o = at::empty({N, M}, self.options());
    if (o.numel() == 0) return o;
    npurt::Cmd c;
    npuk::TV d = to_tv(o);
    float *a1 = static_cast<float *>(c.scratch((size_t)N * 4));
    npuk::TV a1v = npuk::tv_contig(a1, NPU_DT_F32, {N}), v1v = to_tv(v1);
    bool ok = npuk::elementwise(c, NPU_V_AXPBY, a1v, &v1v, nullptr, nullptr, (float)alpha.toDouble(), 0.f);
    npuk::TV s1 = d, s2 = to_tv(v2), s0;
    s1.p = a1; s1.dt = NPU_DT_F32; s1.es = 4; s1.st[0] = 1; s1.st[1] = 0;
    s2.nd = 2; s2.sz[0] = N; s2.sz[1] = M; s2.st[0] = 0; s2.st[1] = v2.stride(0);
    const double b = beta.toDouble();
    if (b != 0.0) s0 = to_tv_bcast(self, {N, M});
    ok = ok && npuk::elementwise(c, NPU_V_RANK1, d, b != 0.0 ? &s0 : nullptr, &s1, &s2, (float)b);
    if (ok) {
      run("aten::addr", c);
      return o;
    }
  }
  return NPU_FALLBACK(addr, self, v1, v2, beta, alpha);
}

// ------------------------------------------------------- gather / embed ---
bool indices_in_range(const Tensor &idx, int64_t n) {
  Tensor ic = idx;
  if (idx.scalar_type() == at::kLong) {
    const int64_t *p = idx.const_data_ptr<int64_t>();
    for (int64_t i = 0; i < idx.numel(); i++)
      if (p[i] < 0 || p[i] >= n) return false;
  } else {
    const int32_t *p = idx.const_data_ptr<int32_t>();
    for (int64_t i = 0; i < idx.numel(); i++)
      if (p[i] < 0 || p[i] >= n) return false;
  }
  return true;
}

Tensor embedding_f(const Tensor &weight, const Tensor &indices, int64_t padding_idx, bool scale_grad_by_freq, bool sparse) {
  if (native_enabled("aten::embedding") && is_npu(weight) && weight.dim() == 2 && is_host_mem(indices) &&
      (indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt) &&
      (weight.size(1) <= 1 || weight.stride(1) == 1) && !weight.is_conj() && !weight.is_neg()) {
    Tensor idx = indices.contiguous();
    if (indices_in_range(idx, weight.size(0))) {
      std::vector<int64_t> shape(indices.sizes().begin(), indices.sizes().end());
      shape.push_back(weight.size(1));
      Tensor o = at::empty(shape, weight.options());
      int64_t es = weight.element_size(), rb = weight.size(1) * es;
      npurt::Cmd c;
      if (o.numel() == 0) return o;
      if (npuk::gather_rows(c, o.data_ptr(), rb, weight.const_data_ptr(), weight.stride(0) * es, rb, idx.const_data_ptr(),
                            idx.scalar_type() == at::kLong ? NPU_DT_I64 : NPU_DT_I32, idx.numel())) {
        run("aten::embedding", c);
        return o;
      }
    }
  }
  return NPU_FALLBACK(embedding, weight, indices, padding_idx, scale_grad_by_freq, sparse);
}

Tensor index_select_f(const Tensor &self, int64_t dim, const Tensor &index) {
  if (native_enabled("aten::index_select") && is_npu(self) && self.dim() > 0 && is_host_mem(index) && index.dim() <= 1 &&
      (index.scalar_type() == at::kLong || index.scalar_type() == at::kInt) && !self.is_conj() && !self.is_neg()) {
    int64_t d = at::maybe_wrap_dim(dim, self.dim());
    Tensor idx = index.contiguous();
    // inner block (dims after d) must be one contiguous run
    int64_t inner = 1;
    bool contig = true;
    for (int64_t i = self.dim() - 1; i > d; i--) {
      if (self.size(i) != 1 && self.stride(i) != inner) contig = false;
      inner *= self.size(i);
    }
    int64_t outer = 1;
    for (int64_t i = 0; i < d; i++) outer *= self.size(i);
    if (contig && outer <= 4096 && indices_in_range(idx, self.size(d))) {
      std::vector<int64_t> shape(self.sizes().begin(), self.sizes().end());
      int64_t n = idx.numel();
      shape[d] = n;
      Tensor o = at::empty(shape, self.options());
      if (o.numel() == 0) return o;
      int64_t es = self.element_size(), rb = inner * es;
      npurt::Cmd c;
      bool ok = true;
      for (int64_t oi = 0; oi < outer && ok; oi++) {
        int64_t off = 0, rem = oi;
        for (int64_t i = d - 1; i >= 0; i--) {
          off += (rem % self.size(i)) * self.stride(i);
          rem /= self.size(i);
        }
        const char *src = static_cast<const char *>(self.const_data_ptr()) + off * es;
        char *dst = static_cast<char *>(o.data_ptr()) + oi * n * rb;
        ok = npuk::gather_rows(c, dst, rb, src, self.stride(d) * es, rb, idx.const_data_ptr(),
                               idx.scalar_type() == at::kLong ? NPU_DT_I64 : NPU_DT_I32, n);
      }
      if (ok) {
        run("aten::index_select", c);
        return o;
      }
    }
  }
  return NPU_FALLBACK(index_select, self, dim, index);
}

// ------------------------------------------------------------------ cat ---
bool copy_conv_ok(at::ScalarType s, at::ScalarType d) {
  if (s == d) return true;
  if (d == at::kBool) return false;
  int sd = npu_dt(s), dd = npu_dt(d);
  if (sd == NPU_DT_NONE || dd == NPU_DT_NONE) return false;
  return npuk::is_float_dt(dd) || ((dd == NPU_DT_I32 || dd == NPU_DT_I64) && (sd == NPU_DT_I8 || sd == NPU_DT_U8));
}

// Depthwise 1-D convolution: Gated DeltaNet's short causal conv (HF F.conv1d with groups = channels, one input
// channel per group, stride / dilation 1, symmetric padding), accumulated in fp32 like the CPU kernel, with the
// channels as the VEC columns (the VXU streams a column at stride 0 or 1): the sum over the K taps of shifted
// channels-last input views times each tap's per-channel weight.  A channel-major input (HF decode: the cached
// window [B, C, K + 1]) is first transposed by an identity GEMM (B in N x K layout; exact), as are the weights; the
// result is returned in channels-last memory as a [B, C, Lout] view (HF transposes it straight back to [B, L, C]).
// Other layouts go to the zero-copy CPU fallback.
// fp32 n x n identity on the npu device, kept per n (the conv's transposes; at::eye would run on the CPU fallback)
const Tensor &eye_npu(int64_t n, const at::TensorOptions &fo) {
  static std::mutex mu;
  static auto *eyes = new std::map<int64_t, Tensor>;  // never destroyed: no npu frees after the allocator is gone
  std::lock_guard<std::mutex> g(mu);
  auto it = eyes->find(n);
  if (it == eyes->end()) it = eyes->emplace(n, at::eye(n, fo.device(at::kCPU)).to(fo.device())).first;
  return it->second;
}

Tensor convolution_f(const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias,
                     c10::SymIntArrayRef stride, c10::SymIntArrayRef padding, c10::SymIntArrayRef dilation,
                     bool transposed, c10::SymIntArrayRef output_padding, c10::SymInt groups) {
  const bool hasb = bias.has_value() && bias->defined();
  bool ok = native_enabled("aten::convolution") && !transposed && input.dim() == 3 && weight.dim() == 3 &&
            stride.size() == 1 && stride[0] == 1 && dilation.size() == 1 && dilation[0] == 1 && padding.size() == 1 &&
            is_npu(input) && is_npu(weight) && (!hasb || is_npu(*bias)) && input.is_floating_point() &&
            !input.is_complex() && weight.scalar_type() == input.scalar_type() && groups == input.sym_size(1) &&
            weight.sym_size(0) == input.sym_size(1) && weight.sym_size(1) == 1;
  if (ok) {
    const int64_t B = input.size(0), C = input.size(1), L = input.size(2), K = weight.size(2);
    const int64_t p = padding[0].expect_int(), Lout = L + 2 * p - K + 1;
    const auto f32 = [](const Tensor &t) { return t.scalar_type() == at::kFloat ? t : t.to(at::kFloat); };
    const bool cl = input.stride(1) == 1 || C == 1;
    if (Lout > 0 && C > 0 && B > 0 && L > 0 && (cl || input.is_contiguous())) {
      const auto fo = input.options().dtype(at::kFloat);
      // [B, L, C], channels contiguous
      const Tensor xcl = cl ? f32(input).transpose(1, 2) : at::matmul(eye_npu(L, fo), f32(input).transpose(1, 2));
      Tensor xl = at::zeros({B, L + 2 * p, C}, fo);
      xl.narrow(1, p, L).copy_(xcl);
      const Tensor wt = at::mm(eye_npu(K, fo), f32(weight).reshape({C, K}).t());  // [K, C]
      Tensor out = at::mul(xl.narrow(1, 0, Lout), wt.select(0, 0));                  // [B, Lout, C] * [C]
      for (int64_t k = 1; k < K; k++) out.add_(at::mul(xl.narrow(1, k, Lout), wt.select(0, k)));
      if (hasb) out.add_(f32(*bias));
      out = out.transpose(1, 2);
      return input.scalar_type() == at::kFloat ? out : out.to(input.scalar_type());
    }
  }
  return NPU_FALLBACK_SYMINT(convolution, input, weight, bias, stride, padding, dilation, transposed, output_padding,
                             groups);
}

Tensor cat_f(const at::ITensorListRef &tensors, int64_t dim) {
  std::vector<Tensor> ts;
  for (const Tensor &t : tensors) ts.push_back(t);
  bool ok = native_enabled("aten::cat") && !ts.empty();
  const Tensor *ref = nullptr;
  at::ScalarType rt = at::kBool;
  bool first = true;
  for (const Tensor &t : ts) {
    if (!is_npu(t) || t.is_conj() || t.is_neg() || t.is_complex()) { ok = false; break; }
    rt = first ? t.scalar_type() : c10::promoteTypes(rt, t.scalar_type());
    first = false;
    if (t.dim() == 1 && t.size(0) == 0) continue;  // legacy empty tensors are skipped
    if (!ref) ref = &t;
  }
  if (ok && ref) {
    int64_t d = at::maybe_wrap_dim(dim, ref->dim());
    std::vector<int64_t> shape(ref->sizes().begin(), ref->sizes().end());
    int64_t total = 0;
    for (const Tensor &t : ts) {
      if (t.dim() == 1 && t.size(0) == 0) continue;
      if (t.dim() != ref->dim()) { ok = false; break; }
      for (int64_t i = 0; i < t.dim(); i++)
        if (i != d && t.size(i) != ref->size(i)) ok = false;
      if (!copy_conv_ok(t.scalar_type(), rt)) ok = false;
      total += t.size(d);
    }
    if (ok) {
      shape[d] = total;
      Tensor o = at::empty(shape, ref->options().dtype(rt));
      for (const Tensor &t : ts)
        if (partial_overlap(o, t)) ok = false;
      npurt::Cmd c;
      int64_t off = 0;
      for (const Tensor &t : ts) {
        if (!ok) break;
        if (t.dim() == 1 && t.size(0) == 0) continue;
        Tensor dst = o.narrow(d, off, t.size(d));
        off += t.size(d);
        npuk::TV dv = to_tv(dst), sv = to_tv(t);
        if (t.scalar_type() == at::kBool) sv.dt = NPU_DT_U8;
        ok = npuk::copy(c, dv, sv);
      }
      if (ok) {
        run("aten::cat", c);
        return o;
      }
    }
  }
  return NPU_FALLBACK(cat, tensors, dim);
}

// ----------------------------------------------------------------- SDPA ---
constexpr int64_t SDP_MATH = 0, SDP_OVERRIDEABLE = 4;

bool sdpa_supported(const Tensor &q, const Tensor &k, const Tensor &v, const std::optional<Tensor> &mask, double dropout,
                    bool enable_gqa) {
  if (!native_enabled("aten::_scaled_dot_product_fused_attention_overrideable")) return false;
  if (dropout != 0.0) return false;
  if (q.dim() != 4 || k.dim() != 4 || v.dim() != 4) return false;
  if (!float_npu(q) || !float_npu(k) || !float_npu(v)) return false;
  if (q.scalar_type() != k.scalar_type() || q.scalar_type() != v.scalar_type()) return false;
  if (at::GradMode::is_enabled() && (q.requires_grad() || k.requires_grad() || v.requires_grad())) return false;
  if (k.size(1) == 0 || k.size(1) != v.size(1)) return false;
  if (q.size(1) != k.size(1) && !(enable_gqa && q.size(1) % k.size(1) == 0)) return false;
  if (q.size(0) != k.size(0) || k.size(0) != v.size(0) || q.size(3) != k.size(3) || k.size(2) != v.size(2)) return false;
  if (mask && mask->defined()) {
    if (!is_npu(*mask)) return false;
    if (!(mask->scalar_type() == at::kBool || is_float(mask->scalar_type()))) return false;
    if (mask->requires_grad() && at::GradMode::is_enabled()) return false;
    if (!at::is_expandable_to(mask->sizes(), {q.size(0), q.size(1), q.size(2), k.size(2)})) return false;
  }
  return true;
}

int64_t fused_sdp_choice(const Tensor &q, const Tensor &k, const Tensor &v, const std::optional<Tensor> &mask,
                         double dropout, bool is_causal, std::optional<double> scale, bool enable_gqa) {
  return sdpa_supported(q, k, v, mask, dropout, enable_gqa) ? SDP_OVERRIDEABLE : SDP_MATH;
}

std::tuple<Tensor, Tensor, Tensor, Tensor, c10::SymInt, c10::SymInt, Tensor, Tensor, Tensor> sdpa_overrideable(
    const Tensor &query, const Tensor &key, const Tensor &value, const std::optional<Tensor> &attn_bias, double dropout_p,
    bool is_causal, bool return_debug_mask, std::optional<double> scale) {
  const int64_t B = query.size(0), Hq = query.size(1), Lq = query.size(2), D = query.size(3), Lk = key.size(2),
                Dv = value.size(3);
  const double sc = scale ? *scale : 1.0 / std::sqrt((double)D);
  Tensor out;
  bool done = false;
  if (sdpa_supported(query, key, value, attn_bias, dropout_p, true) && Lk > 0) {
    Tensor q = query.stride(-1) == 1 ? query : query.contiguous();
    Tensor k = key.stride(-1) == 1 ? key : key.contiguous();
    Tensor v = value.stride(-1) == 1 ? value : value.contiguous();
    Tensor m;
    if (attn_bias && attn_bias->defined()) {
      m = *attn_bias;
      if (m.scalar_type() == at::kBool) {
        Tensor z = at::scalar_tensor(0.f), ninf = at::scalar_tensor(-std::numeric_limits<float>::infinity());
        z.unsafeGetTensorImpl()->set_wrapped_number(true);
        ninf.unsafeGetTensorImpl()->set_wrapped_number(true);
        m = at::where(m, z, ninf).to(at::kFloat);
      }
      m = m.expand({B, Hq, Lq, Lk});
    }
    out = at::empty({B, Hq, Lq, Dv}, query.options());
    npuk::TV mt;
    if (m.defined()) mt = to_tv(m);
    npurt::Cmd c;
    if (npuk::sdpa(c, to_tv(out), to_tv(q), to_tv(k), to_tv(v), m.defined() ? &mt : nullptr, is_causal, (float)sc)) {
      run("aten::_scaled_dot_product_fused_attention_overrideable", c);
      done = true;
    }
  }
  if (!done) {
    // composite math path (itself made of native npu ops / fallbacks)
    bool gqa = key.size(1) != query.size(1);
    out = std::get<0>(at::_scaled_dot_product_attention_math(query, key, value, attn_bias, dropout_p, is_causal,
                                                             std::nullopt, scale, gqa));
  }
  Tensor lse = at::empty({B, Hq, Lq}, query.options().dtype(at::kFloat));
  Tensor empty = at::empty({0}, query.options());
  return {out, lse, Tensor(), Tensor(), c10::SymInt(Lq), c10::SymInt(Lk), empty, empty, empty};
}

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  // binary
  m.impl("add.Tensor", TORCH_FN(add_t));
  m.impl("add_.Tensor", TORCH_FN(add__t));
  m.impl("add.out", TORCH_FN(add_out));
  m.impl("sub.Tensor", TORCH_FN(sub_t));
  m.impl("sub_.Tensor", TORCH_FN(sub__t));
  m.impl("sub.out", TORCH_FN(sub_out));
  m.impl("rsub.Tensor", TORCH_FN(rsub_t));
  m.impl("mul.Tensor", TORCH_FN(mul_t));
  m.impl("mul_.Tensor", TORCH_FN(mul__t));
  m.impl("mul.out", TORCH_FN(mul_out));
  m.impl("div.Tensor", TORCH_FN(div_t));
  m.impl("div_.Tensor", TORCH_FN(div__t));
  m.impl("div.out", TORCH_FN(div_out));
  m.impl("maximum", TORCH_FN(maximum_t));
  m.impl("minimum", TORCH_FN(minimum_t));
#define CMP_REG(N)                                \
  m.impl(#N ".Tensor", TORCH_FN(N##_t));          \
  m.impl(#N "_.Tensor", TORCH_FN(N##__t));        \
  m.impl(#N ".Tensor_out", TORCH_FN(N##_out));    \
  m.impl(#N ".Scalar", TORCH_FN(N##_s));
  CMP_REG(gt) CMP_REG(lt) CMP_REG(ge) CMP_REG(le) CMP_REG(eq) CMP_REG(ne)
  m.impl("where.self", TORCH_FN(where_self));
  m.impl("masked_fill_.Scalar", TORCH_FN(masked_fill_s));
  m.impl("masked_fill_.Tensor", TORCH_FN(masked_fill_t));
  // unary
#define UN_REG(N)                          \
  m.impl(#N, TORCH_FN(N##_f));             \
  m.impl(#N "_", TORCH_FN(N##_i));         \
  m.impl(#N ".out", TORCH_FN(N##_o));
  UN_REG(exp) UN_REG(log) UN_REG(sqrt) UN_REG(rsqrt) UN_REG(reciprocal) UN_REG(tanh) UN_REG(sigmoid) UN_REG(silu)
  UN_REG(abs) UN_REG(neg) UN_REG(sin) UN_REG(cos) UN_REG(erf) UN_REG(floor) UN_REG(trunc)
  m.impl("relu", TORCH_FN(relu_f));
  m.impl("relu_", TORCH_FN(relu_i));
  m.impl("gelu", TORCH_FN(gelu_f));
  m.impl("gelu_", TORCH_FN(gelu_i));
  m.impl("gelu.out", TORCH_FN(gelu_o));
  m.impl("softplus", TORCH_FN(softplus_f));
  m.impl("clamp", TORCH_FN(clamp_f));
  m.impl("clamp_", TORCH_FN(clamp_i));
  m.impl("clamp_min", TORCH_FN(clamp_min_f));
  m.impl("clamp_max", TORCH_FN(clamp_max_f));
  m.impl("pow.Tensor_Scalar", TORCH_FN(pow_ts));
  m.impl("pow_.Scalar", TORCH_FN(pow_ts_i));
  // reductions
  m.impl("sum.dim_IntList", TORCH_FN(sum_dim));
  m.impl("mean.dim", TORCH_FN(mean_dim));
  m.impl("amax", TORCH_FN(amax_f));
  m.impl("amin", TORCH_FN(amin_f));
  m.impl("max.dim", TORCH_FN(max_dim));
  m.impl("min.dim", TORCH_FN(min_dim));
  m.impl("max", TORCH_FN(max_all));
  m.impl("min", TORCH_FN(min_all));
  m.impl("argmax", TORCH_FN(argmax_f));
  m.impl("argmin", TORCH_FN(argmin_f));
  m.impl("var.correction", TORCH_FN(var_corr));
  m.impl("std.correction", TORCH_FN(std_corr));
  m.impl("linalg_vector_norm", TORCH_FN(vector_norm));
  m.impl("prod.dim_int", TORCH_FN(prod_dim));
  m.impl("cumsum", TORCH_FN(cumsum_f));
  m.impl("dot", TORCH_FN(dot_f));
  m.impl("addr", TORCH_FN(addr_f));
  // softmax / norm
  m.impl("_softmax", TORCH_FN(softmax_f));
  m.impl("_log_softmax", TORCH_FN(log_softmax_f));
  m.impl("native_layer_norm", TORCH_FN(native_layer_norm));
  // matmul
  m.impl("mm", TORCH_FN(mm_f));
  m.impl("mm.out", TORCH_FN(mm_out));
  m.impl("bmm", TORCH_FN(bmm_f));
  m.impl("addmm", TORCH_FN(addmm_f));
  m.impl("baddbmm", TORCH_FN(baddbmm_f));
  m.impl("mv", TORCH_FN(mv_f));
  // data movement
  m.impl("embedding", TORCH_FN(embedding_f));
  m.impl("index_select", TORCH_FN(index_select_f));
  m.impl("cat", TORCH_FN(cat_f));
  // attention
  m.impl("_scaled_dot_product_fused_attention_overrideable", TORCH_FN(sdpa_overrideable));
  // convolution: depthwise 1-D natively (convolution_f), the rest through the CPU fallback; ops whose
  // CompositeExplicit kernels would route a non-CPU/CUDA backend to *_overrideable stubs: send the whole op to the
  // zero-copy CPU fallback
  m.impl("convolution", TORCH_FN(convolution_f));
  for (const char *op : {"convolution_backward", "convolution_overrideable", "convolution_backward_overrideable"})
    m.impl(op, torch::CppFunction::makeFromBoxedFunction<&npu_fallback>());
}

}  // namespace tnpu

namespace at::native {
REGISTER_PRIVATEUSE1_DISPATCH(_fused_sdp_choice_stub, &tnpu::fused_sdp_choice);
}
