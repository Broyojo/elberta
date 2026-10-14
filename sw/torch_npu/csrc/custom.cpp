// npu:: custom operators: W4A8 linear, Q4 weight quantiser, fused RMSNorm.
#include <ATen/ATen.h>
#include <c10/util/Half.h>
#include <torch/library.h>

#include <cmath>

#include "common.h"

namespace tnpu {
namespace {

using at::Tensor;

inline bool is_float(at::ScalarType t) { return t == at::kFloat || t == at::kBFloat16 || t == at::kHalf; }

void check_w4a8(const Tensor &x, const Tensor &qw, const Tensor &sw, const std::optional<Tensor> &bias) {
  TORCH_CHECK(is_float(x.scalar_type()), "linear_w4a8: x must be float32/bfloat16/float16");
  TORCH_CHECK(qw.dim() == 2 && qw.scalar_type() == at::kByte, "linear_w4a8: qweight must be uint8 [N, ceil(K/2)]");
  TORCH_CHECK(sw.dim() == 2 && sw.scalar_type() == at::kHalf, "linear_w4a8: scales must be float16 [N, ceil(K/32)]");
  const int64_t K = x.size(-1), N = qw.size(0);
  TORCH_CHECK(qw.size(1) == (K + 1) / 2, "linear_w4a8: qweight has ", qw.size(1), " bytes per row, expected ", (K + 1) / 2);
  TORCH_CHECK(sw.size(0) == N && sw.size(1) == (K + 31) / 32, "linear_w4a8: bad scales shape");
  if (bias && bias->defined()) TORCH_CHECK(bias->numel() == N, "linear_w4a8: bias must have N elements");
}

// Reference implementation (CPU): the same arithmetic as the NPU path
// (block-32 activation quantisation with fp16 scales, exact integer block dot
// products, sequential fp32 FMA accumulation of dot*scale).
Tensor linear_w4a8_ref(const Tensor &x_, const Tensor &qw_, const Tensor &sw_, const std::optional<Tensor> &bias) {
  check_w4a8(x_, qw_, sw_, bias);
  const int64_t K = x_.size(-1), N = qw_.size(0), nb = (K + 31) / 32;
  Tensor x = x_.reshape({-1, K}).to(at::kFloat).contiguous();
  Tensor qw = qw_.contiguous(), sw = sw_.contiguous();
  Tensor b = bias && bias->defined() ? bias->to(at::kFloat).contiguous() : Tensor();
  const int64_t M = x.size(0);
  std::vector<int8_t> q((size_t)(M * nb * 32), 0);
  std::vector<float> sa((size_t)(M * nb));
  const float *px = x.const_data_ptr<float>();
  const float inv127 = (float)(1.0 / 127.0);
  for (int64_t m = 0; m < M; m++)
    for (int64_t k = 0; k < nb; k++) {
      float amax = 0.f;
      for (int64_t j = k * 32; j < std::min(K, k * 32 + 32); j++) amax = std::max(amax, std::fabs(px[m * K + j]));
      float s = (float)c10::Half(amax * inv127);
      sa[m * nb + k] = s;
      float r = s == 0.f ? 0.f : 1.f / s;
      for (int64_t j = k * 32; j < std::min(K, k * 32 + 32); j++) {
        float v = std::nearbyint(px[m * K + j] * r);
        v = std::min(127.f, std::max(-127.f, v));
        q[(size_t)(m * nb * 32 + j)] = (int8_t)v;
      }
    }
  Tensor out = at::empty({M, N}, x_.options().device(c10::kCPU).dtype(at::kFloat));
  float *po = out.data_ptr<float>();
  const uint8_t *pw = qw.const_data_ptr<uint8_t>();
  const at::Half *ps = sw.const_data_ptr<at::Half>();
  const int64_t ldw = qw.size(1);
  std::vector<int8_t> wrow((size_t)(nb * 32));
  for (int64_t n = 0; n < N; n++) {
    std::fill(wrow.begin(), wrow.end(), 0);
    for (int64_t k = 0; k < K; k++) {
      int v = (k & 1) ? (pw[n * ldw + k / 2] >> 4) : (pw[n * ldw + k / 2] & 15);
      wrow[k] = (int8_t)(v >= 8 ? v - 16 : v);
    }
    for (int64_t m = 0; m < M; m++) {
      float acc = 0.f;
      for (int64_t k = 0; k < nb; k++) {
        int32_t dot = 0;
        for (int j = 0; j < 32; j++) dot += (int32_t)q[(size_t)(m * nb * 32 + k * 32 + j)] * wrow[k * 32 + j];
        float s = sa[m * nb + k] * (float)ps[n * nb + k];
        acc = std::fma((float)dot, s, acc);
      }
      if (b.defined()) acc = acc + b.const_data_ptr<float>()[n];
      po[m * N + n] = acc;
    }
  }
  std::vector<int64_t> shape(x_.sizes().begin(), x_.sizes().end());
  shape.back() = N;
  return out.to(x_.options().dtype(x_.scalar_type())).view(shape);
}

Tensor linear_w4a8_npu(const Tensor &x, const Tensor &qw, const Tensor &sw, const std::optional<Tensor> &bias) {
  check_w4a8(x, qw, sw, bias);
  const int64_t K = x.size(-1), N = qw.size(0);
  if (native_enabled("npu::linear_w4a8") && is_npu(x) && is_npu(qw) && is_npu(sw) && qw.is_contiguous() &&
      sw.is_contiguous() && K > 0) {
    Tensor x2 = x.reshape({-1, K});
    if (x2.stride(1) != 1) x2 = x2.contiguous();
    Tensor b = bias && bias->defined() ? bias->to(at::kFloat).contiguous() : Tensor();
    const int64_t M = x2.size(0);
    std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end());
    shape.back() = N;
    Tensor out = at::empty(shape, x.options());
    if (out.numel() == 0) return out;
    npurt::Cmd c;
    if (npuk::linear_w4a8(c, to_tv(out.view({M, N})), to_tv(x2), qw.const_data_ptr(), sw.const_data_ptr(),
                          b.defined() ? b.const_data_ptr<float>() : nullptr, N)) {
      run("npu::linear_w4a8", c);
      return out;
    }
  }
  // zero-copy CPU reference on the same memory
  return linear_w4a8_ref(x.cpu(), qw.cpu(), sw.cpu(), bias ? std::optional<Tensor>(bias->cpu()) : std::nullopt).to(x.device());
}

// Q4 (block-32, symmetric, Q4_0-style) weight quantiser.  Returns
// qweight uint8 [N, ceil(K/2)] (element 2i in the low nibble, two's
// complement int4) and fp16 scales [N, ceil(K/32)]:  w ~= q * scale.
std::tuple<Tensor, Tensor> quantize_q4(const Tensor &w_) {
  TORCH_CHECK(w_.dim() == 2 && w_.is_floating_point(), "quantize_q4: expected a 2-D float weight [N, K]");
  Tensor w = w_.to(at::kFloat).contiguous();
  const int64_t N = w.size(0), K = w.size(1), nb = (K + 31) / 32, kb = (K + 1) / 2;
  Tensor qw = at::zeros({N, kb}, w_.options().dtype(at::kByte));
  Tensor sw = at::empty({N, nb}, w_.options().dtype(at::kHalf));
  const float *pw = w.const_data_ptr<float>();
  uint8_t *pq = qw.data_ptr<uint8_t>();
  at::Half *ps = sw.data_ptr<at::Half>();
  for (int64_t n = 0; n < N; n++)
    for (int64_t k = 0; k < nb; k++) {
      float mx = 0.f, amax = 0.f;
      int64_t e = std::min(K, k * 32 + 32);
      for (int64_t j = k * 32; j < e; j++) {
        float v = pw[n * K + j];
        if (std::fabs(v) > amax) { amax = std::fabs(v); mx = v; }
      }
      at::Half d16 = at::Half(mx / -8.f);
      float d = (float)d16;
      ps[n * nb + k] = d16;
      float id = d != 0.f ? 1.f / d : 0.f;
      for (int64_t j = k * 32; j < e; j++) {
        float qv = std::nearbyint(pw[n * K + j] * id);
        int q = (int)std::min(7.f, std::max(-8.f, qv));
        uint8_t nib = (uint8_t)(q & 15);
        uint8_t &byte = pq[n * kb + j / 2];
        byte = (j & 1) ? (uint8_t)((byte & 0x0f) | (nib << 4)) : (uint8_t)((byte & 0xf0) | nib);
      }
    }
  return {qw, sw};
}

Tensor rms_norm_ref(const Tensor &x, const std::optional<Tensor> &weight, double eps, double offset) {
  Tensor xf = x.to(at::kFloat);
  Tensor y = xf * at::rsqrt(xf.pow(2).mean(-1, true) + eps);
  if (weight && weight->defined()) y = y * (weight->to(at::kFloat) + offset);
  else y = y * (1.0 + offset);
  return y.to(x.scalar_type());
}

Tensor rms_norm_npu(const Tensor &x, const std::optional<Tensor> &weight, double eps, double offset) {
  const bool hw = weight && weight->defined();
  if (native_enabled("npu::rms_norm") && is_npu(x) && is_float(x.scalar_type()) && x.dim() >= 1 &&
      (!hw || (is_npu(*weight) && is_float(weight->scalar_type()) && weight->numel() == x.size(-1)))) {
    const int64_t N = x.size(-1);
    Tensor xc = x.contiguous();
    Tensor out = at::empty_like(xc, at::MemoryFormat::Contiguous);
    if (out.numel() == 0) return out;
    const int64_t M = xc.numel() / N;
    Tensor wc = hw ? weight->contiguous().view({N}) : Tensor();
    npuk::TV tw;
    if (hw) tw = to_tv(wc);
    npurt::Cmd c;
    if (npuk::rms_norm(c, to_tv(out.view({M, N})), to_tv(xc.view({M, N})), hw ? &tw : nullptr, (float)eps,
                       hw ? (float)offset : 1.f + (float)offset)) {
      run("npu::rms_norm", c);
      return out;
    }
  }
  return rms_norm_ref(x, weight, eps, offset);
}

}  // namespace

TORCH_LIBRARY(npu, m) {
  m.def("linear_w4a8(Tensor x, Tensor qweight, Tensor scales, Tensor? bias=None) -> Tensor");
  m.def("quantize_q4(Tensor w) -> (Tensor, Tensor)");
  m.def("rms_norm(Tensor x, Tensor? weight, float eps, float offset=0.0) -> Tensor");
}
TORCH_LIBRARY_IMPL(npu, CompositeExplicitAutograd, m) {
  m.impl("linear_w4a8", TORCH_FN(linear_w4a8_ref));
  m.impl("quantize_q4", TORCH_FN(quantize_q4));
  m.impl("rms_norm", TORCH_FN(rms_norm_ref));
}
TORCH_LIBRARY_IMPL(npu, PrivateUse1, m) {
  m.impl("linear_w4a8", TORCH_FN(linear_w4a8_npu));
  m.impl("rms_norm", TORCH_FN(rms_norm_npu));
}

}  // namespace tnpu
