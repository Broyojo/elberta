// libnpu kernel library: maps tensor operations onto NPU descriptors.
//
// Independent of PyTorch: operands are plain strided views (TV = pointer,
// dtype, sizes, element strides).  Every kernel appends descriptors to an
// npurt::Cmd and returns false when the case is not supported by the hardware
// (the caller then runs a CPU implementation instead); it never partially
// emits work in that case.
//
// Layout strategy (elementwise / row ops): size-1 dims are dropped, dims are
// ordered by destination stride and adjacent dims that are contiguous with
// respect to *all* operands are coalesced.  The innermost remaining dim maps
// to the VEC `cols` (column stride in elements, 0 = broadcast), the next to
// `rows` (row stride in bytes), the next to the descriptor's batch dimension
// (batch stride in bytes) and anything left becomes a loop of descriptors.
#pragma once
#include <cstdint>
#include <initializer_list>

#include "npu_isa.h"
#include "npu_runtime.h"
#include "npu_ucode_lib.h"

namespace npuk {

using npurt::Cmd;

constexpr int MAXD = 16;

// Strided tensor view.  `dt` is an npu_dtype, or NPU_DT_NONE for element types
// the compute units do not know (f64, complex, int16 ...): those can still be
// moved by COPY2D/GATHER, which only need the element size `es`.
struct TV {
  void *p = nullptr;
  int dt = NPU_DT_F32;
  int es = 4;  // bytes per element
  int nd = 0;
  int64_t sz[MAXD] = {};
  int64_t st[MAXD] = {};  // element strides
  int64_t numel() const;
  bool contiguous() const;
  int64_t size(int d) const { return sz[d < 0 ? d + nd : d]; }
  int64_t stride(int d) const { return st[d < 0 ? d + nd : d]; }
};

unsigned dt_bytes(int dt);
TV tv(void *p, int dt, int nd, const int64_t *sz, const int64_t *st);
TV tv_contig(void *p, int dt, std::initializer_list<int64_t> sizes);
TV tv_contig(void *p, int dt, int nd, const int64_t *sz);
// a scalar broadcast to `shape`'s sizes (all strides 0)
TV tv_scalar(const void *p, int dt, const TV &shape);
TV tv_permute(const TV &t, const int *perm);

inline bool is_float_dt(int dt) { return dt == NPU_DT_F32 || dt == NPU_DT_BF16 || dt == NPU_DT_F16; }
// dtypes whose every value survives a trip through the VXU's fp32 lanes
inline bool vec_exact_dt(int dt) { return is_float_dt(dt) || dt == NPU_DT_I8 || dt == NPU_DT_U8; }

// ------------------------------------------------------------ elementwise --
// dst = program fn applied to (src0, src1, src2); sources must already be
// broadcast to dst's shape (stride 0).  nullptr = absent stream (loads 0).
bool elementwise(Cmd &c, unsigned fn, const TV &dst, const TV *s0, const TV *s1 = nullptr, const TV *s2 = nullptr,
                 float imm0 = 0.f, float imm1 = 0.f, float imm2 = 0.f, float imm3 = 0.f);

// ------------------------------------------------------------ row ops -----
// Run a row program along dimension `dim` (the VEC `cols`); every operand has
// the same sizes; outputs of reductions use stride 0 along `dim`; per-column
// parameter streams (norm weights) use stride 0 along the other dims.
// out1 (second output) is the aux stream: it shares the src2 slot.
bool rowop(Cmd &c, unsigned fn, int dim, const TV &dst, const TV *s0, const TV *s1, const TV *s2, const float imm[4]);

// Reduction of `src` over the dims in `mask` (bit d) into dst, which has the
// same rank with size 1 at the reduced dims.  fn in {RSUM, RMAX, RMIN, RPROD,
// RARGMAX, RARGMIN, RSUMSQ}; imm0 scales RSUM (mean).  Argmax/argmin need a
// single reduced dim.
bool reduce(Cmd &c, unsigned fn, const TV &dst, const TV &src, uint64_t mask, float imm0 = 0.f);

// softmax / log_softmax along dim
bool softmax(Cmd &c, const TV &dst, const TV &src, int dim, bool log);

// layer norm over the last dim (callers flatten the normalized shape);
// w/b may be null; mean/rstd (keepdim-shaped [.., 1]) may be null.
bool layer_norm(Cmd &c, const TV &dst, const TV &x, const TV *w, const TV *b, float eps, const TV *mean, const TV *rstd);
// RMS norm over the last dim: dst = x * rsqrt(mean(x^2)+eps) * (w + w_offset)  (w == null: * w_offset)
bool rms_norm(Cmd &c, const TV &dst, const TV &x, const TV *w, float eps, float w_offset);

// cumulative sum along dim
bool cumsum(Cmd &c, const TV &dst, const TV &src, int dim);

// ---------------------------------------------------------- data movement --
// dst = src (same shape; dtype conversion through the VXU where exact).
bool copy(Cmd &c, const TV &dst, const TV &src);
// fill dst with one value given as bytes of dst's element type
bool fill(Cmd &c, const TV &dst, const void *value);
// dst[i, :] = src[idx[i], :] for rows of `row_bytes` (embedding / index_select)
bool gather_rows(Cmd &c, void *dst, int64_t dst_rs, const void *src, int64_t src_rs, int64_t row_bytes, const void *idx,
                 int idx_dt, int64_t count);

// ------------------------------------------------------------------ GEMM --
// out[b] = alpha * a[b] @ bm[b / bdiv]  (+ beta * out[b] if accum) (+ bias)
// a: [batch, M, K], bm: [batchB, K, N], out: [batch, M, N] (3-D views; batch
// stride 0 = broadcast).  Float dtypes only (FP GEMM, sequential fp32 FMA).
// bias: fp32[N] or null.
bool matmul(Cmd &c, const TV &out, const TV &a, const TV &bm, const float *bias, float alpha, float beta, bool accum,
            int64_t bdiv = 1);

// W4A8 linear: out[M,N] = Q8(x[M,K]) x Q4(w[N,K])^T (+bias), block-32 scales.
// qw: int4 packed [N, ceil(K/2)] bytes (element 2i in the low nibble),
// sw: fp16 [N, ceil(K/32)].  Activations quantised on the NPU (QUANT_Q8).
bool linear_w4a8(Cmd &c, const TV &out, const TV &x, const void *qw, const void *sw, const float *bias, int64_t N);

// Scaled dot-product attention.  q [B,Hq,Lq,D], k [B,Hkv,Lk,D], v [B,Hkv,Lk,Dv],
// out [B,Hq,Lq,Dv]; Hq % Hkv == 0 (GQA via the GEMM batch divisor); mask is an
// additive float mask broadcast to [B,Hq,Lq,Lk] (strides 0) or null; causal is
// top-left aligned (PyTorch semantics).
bool sdpa(Cmd &c, const TV &out, const TV &q, const TV &k, const TV &v, const TV *mask, bool causal, float scale);

}  // namespace npuk
