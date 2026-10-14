/*
 * Xnpu -- instruction set of the edge-LLM NPU.  This header is the canonical
 * definition shared by the functional model, the runtime, the RTL testbenches
 * and the PyTorch backend.  See docs/isa.md for prose.
 *
 * Two levels:
 *   1. RISC-V custom-0 instructions (RoCC, opcode 0b0001011) issued by a hart.
 *   2. 128-byte operator descriptors that live in ordinary (unified, virtual)
 *      memory and are fetched by the NPU when a hart executes npu.exec.
 *
 * All addresses in descriptors are virtual addresses of the issuing process;
 * the NPU translates them with its own TLB backed by the hart's page-table
 * walker, so any CPU pointer (e.g. a PyTorch tensor's data_ptr) is valid.
 */
#ifndef NPU_ISA_H
#define NPU_ISA_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- RoCC ---- */
/* funct7 values for custom-0 */
enum npu_funct {
  NPU_F_EXEC   = 0, /* rs1 = descriptor VA, rs2 = count. Async; stalls only if queue full. */
  NPU_F_SETR   = 1, /* rs1 = value, rs2 = P-register index. Ordered with EXEC stream.     */
  NPU_F_GETR   = 2, /* rd  = P[rs2] after all earlier work completed.                     */
  NPU_F_FENCE  = 3, /* rd  = error status after all earlier work completed (0 = ok).      */
  NPU_F_STATUS = 4, /* rd  = {err[63:48], busy[32], outstanding[31:0]} (non-blocking).     */
  NPU_F_CFG    = 5, /* rs1 = value, rs2 = key (see npu_cfg_key).                           */
  NPU_F_PERF   = 6, /* rd  = performance counter rs2 (see npu_perf_ctr).                   */
};

enum npu_cfg_key { NPU_CFG_CTRL = 0, NPU_CFG_PERF_RESET = 1 };

enum npu_perf_ctr {
  NPU_PERF_CYCLES_BUSY = 0,
  NPU_PERF_BYTES_RD    = 1,
  NPU_PERF_BYTES_WR    = 2,
  NPU_PERF_MACS        = 3, /* int MACs (BF16 MACs counted in NPU_PERF_FMACS) */
  NPU_PERF_FMACS       = 4,
  NPU_PERF_VEC_ELEMS   = 5,
  NPU_PERF_DESCS       = 6,
  NPU_PERF_TLB_MISSES  = 7,
  NPU_PERF_NUM         = 8,
};

#define NPU_NUM_PREGS 64
#define NPU_DESC_BYTES 128
#define NPU_DESC_WORDS 32 /* 32-bit slots */
#define NPU_QBLK 32       /* quantisation block length along the reduction dim */

/* ---------------------------------------------------------- data types ---- */
enum npu_dtype {
  NPU_DT_F32  = 0,
  NPU_DT_BF16 = 1,
  NPU_DT_F16  = 2,
  NPU_DT_I8   = 3,
  NPU_DT_I4   = 4, /* packed two per byte, element 2i in low nibble, two's complement */
  NPU_DT_I32  = 5,
  NPU_DT_U8   = 6,
  NPU_DT_I64  = 7,
  NPU_DT_NONE = 15,
};

/* bytes per element (I4 handled specially: 0.5) */
static inline unsigned npu_dtype_bits(unsigned dt) {
  switch (dt) {
  case NPU_DT_F32: case NPU_DT_I32: return 32;
  case NPU_DT_BF16: case NPU_DT_F16: return 16;
  case NPU_DT_I8: case NPU_DT_U8: return 8;
  case NPU_DT_I4: return 4;
  case NPU_DT_I64: return 64;
  default: return 0;
  }
}

/* ---------------------------------------------------------- opcodes ------ */
enum npu_opcode {
  NPU_OP_NOP     = 0x00,
  NPU_OP_SETR    = 0x01, /* P[s2] = imm64(s6..s7)                                  */
  NPU_OP_LOADR   = 0x02, /* P[s2] = *(uint64_t*)addr(s6..s7)                        */
  NPU_OP_ADDR    = 0x03, /* P[s2] = P[s2] + (int64)imm64(s6..s7)                    */
  NPU_OP_STORER  = 0x04, /* *(uint64_t*)addr(s6..s7) = P[s2]  (completion flags)    */
  NPU_OP_BARRIER = 0x05, /* all earlier descriptors complete before later start      */
  NPU_OP_GEMM    = 0x10,
  NPU_OP_VEC     = 0x20,
  NPU_OP_GATHER  = 0x30, /* dst[i,:] = src[idx[i],:]  (embedding lookup)            */
  NPU_OP_COPY2D  = 0x31, /* strided 2-D byte copy (KV-cache append, transposes)      */
};

/* descriptor slot 0: [7:0] opcode, [15:8] flags, [31:16] op-specific */
#define NPU_D_OPCODE(s0) ((s0) & 0xffu)
#define NPU_D_FLAGS(s0)  (((s0) >> 8) & 0xffu)
#define NPU_D_X(s0)      (((s0) >> 16) & 0xffffu)
/* descriptor slot 1: indirect mask.  If bit i (i>=2) is set, slot i holds a
 * P-register index and the value used is P[idx] (the full 64-bit value for an
 * address slot pair, the low 32 bits otherwise; the paired hi slot is ignored). */

/* ------------------------------------------------------------- GEMM ------ *
 *  C[b] = alpha * (A[b] x op(B[g(b)])) + beta * C[b] + bias          b < batch
 *  A : M x K, row-major (lda bytes between rows).
 *  B : N x K row-major ("NK", like nn.Linear.weight)  or K x N ("KN", flag).
 *  Block-scaled integer modes: the reduction is split into blocks of 32 along K;
 *     s   = fp32(sa[m,blk] * sb[n,blk])                       (RNE)
 *     acc = fma(fp32(sum_{k in blk} A[m,k]*B[n,k]), s, acc)    (fused, RNE)
 *  computed sequentially over blocks in ascending k order (the integer block
 *  dot product is exact).
 *  A missing scale pointer (0) means scale 1.0.  FP mode (A,B BF16) accumulates
 *  products exactly per block of 32 then adds to the fp32 accumulator.
 *  g(b) = b / bdiv  (bdiv = slot 30, 0 treated as 1): grouped-query attention.
 * Slots:
 *  0 op|flags|(dtA | dtB<<4 | dtC<<8 | dtS<<12)
 *  1 indirect mask   2 M   3 N   4 K   5 batch
 *  6,7 A   8,9 SA   10,11 B   12,13 SB   14,15 C
 *  16 lda 17 ldb 18 ldc 19 ldsa 20 ldsb   (bytes)
 *  21 bsA 22 bsB 23 bsC 24 bsSA 25 bsSB  (batch strides, bytes)
 *  26,27 bias (fp32[N]) or 0      28 alpha(f32)   29 beta(f32)
 *  30 bdiv  31 reserved
 */
enum npu_gemm_flags {
  NPU_GF_B_KN      = 1 << 0, /* B stored K x N (else N x K) */
  NPU_GF_ACCUM     = 1 << 1, /* beta applies (read-modify-write C) */
  NPU_GF_SB_ROW    = 1 << 2, /* SB is one scale per row n (per-channel), not per block */
  NPU_GF_SA_ROW    = 1 << 3, /* SA is one scale per row m (per-token), not per block */
};

/* -------------------------------------------------------------- VEC ------ *
 * Operates on a [rows x cols] view (per batch) of up to three sources.
 * Element (r,c) of operand X lives at  X + r*rsX + c*csX*elemsize(dtX)
 * (rsX in bytes, csX in elements; csX = 0 broadcasts along columns, rsX = 0
 * broadcasts along rows).  Arithmetic is fp32 internally.
 * Slots:
 *  0 op|flags|(dt0 | dt1<<4 | dtD<<8 | dt2<<12)
 *  1 indirect   2 rows   3 cols   4 fn   5 batch
 *  6,7 src0  8,9 src1  10,11 dst  12,13 src2/aux
 *  14 rs0 15 rs1 16 rsD 17 rs2      (row strides, bytes)
 *  18 cs0 19 cs1 20 csD 21 cs2      (col strides, elements)
 *  22 imm0(f32) 23 imm1(f32) 24 imm2(i32)
 *  25 bs0 26 bs1 27 bsD 28 bs2      (batch strides, bytes)
 *  29 imm3(f32) 30,31 reserved
 */
enum npu_vec_fn {
  /* elementwise:  d = f(s0, s1, s2, imm) */
  NPU_V_COPY = 0,   /* d = s0 (with dtype conversion)              */
  NPU_V_ADD,        /* d = s0 + imm0*s1                            */
  NPU_V_SUB,        /* d = s0 - s1                                 */
  NPU_V_MUL,        /* d = s0 * s1                                 */
  NPU_V_DIV,        /* d = s0 / s1                                 */
  NPU_V_MAX,        /* d = max(s0, s1)                             */
  NPU_V_MIN,        /* d = min(s0, s1)                             */
  NPU_V_FMA,        /* d = s0 * s1 + s2                            */
  NPU_V_AXPBY,      /* d = imm0*s0 + imm1                          */
  NPU_V_EXP,        /* d = exp(s0)                                 */
  NPU_V_LOG,        /* d = log(s0)                                 */
  NPU_V_SQRT,
  NPU_V_RSQRT,
  NPU_V_RECIP,
  NPU_V_TANH,
  NPU_V_SIGMOID,
  NPU_V_SILU,       /* s0 * sigmoid(s0)                            */
  NPU_V_GELU,       /* erf form                                    */
  NPU_V_GELU_TANH,
  NPU_V_RELU,
  NPU_V_ABS,
  NPU_V_NEG,
  NPU_V_SOFTPLUS,   /* log(1+exp(s0))                              */
  NPU_V_SWIGLU,     /* d = silu(s0) * s1                           */
  NPU_V_GEGLU,      /* d = gelu_tanh(s0) * s1                      */
  NPU_V_POW,        /* d = s0 ^ s1                                 */
  NPU_V_CMP_GT,     /* d = s0 > s1                                 */
  NPU_V_CMP_EQ,
  NPU_V_WHERE,      /* d = s0 != 0 ? s1 : s2                       */
  NPU_V_SIN,
  NPU_V_COS,
  NPU_V_ERF,
  NPU_V_FLOOR,
  NPU_V_TRUNC,      /* round toward zero                           */
  NPU_V_SOFTCAP,    /* d = imm0 * tanh(s0 / imm0)                  */
  NPU_V_POWS,       /* d = s0 ^ imm0                               */
  NPU_V_REM,        /* d = fmod-like python remainder              */
  /* row reductions: d[r, 0] */
  NPU_V_RSUM = 64,  /* d = imm0 * sum_c s0                         */
  NPU_V_RMAX,
  NPU_V_RMIN,
  NPU_V_RARGMAX,    /* d (I32/I64) = argmax_c s0                   */
  NPU_V_RSUMSQ,
  NPU_V_RDOT,       /* d = sum_c s0*s1                             */
  NPU_V_RARGMIN,
  NPU_V_RPROD,
  /* fused row operators: d[r, :] */
  NPU_V_SOFTMAX = 96, /* d = softmax(imm0*s0 + mask) ; imm2 = causal offset (-1 = none),
                         imm1 = softcap (0 = none); src2 optional additive mask      */
  NPU_V_RMSNORM,      /* d = s0 * rsqrt(mean(s0^2)+imm0) * (s1 + imm1)  (s1 = weight) */
  NPU_V_LAYERNORM,    /* d = (s0-mean)*rsqrt(var+imm0) * s1 + s2                    */
  NPU_V_ROPE,         /* rotary: s1 = cos[rows x cols/2], s2 = sin; imm2: 0 = half-split
                         (NeoX), 1 = interleaved (GPT-J). Rotates first `cols` elems.  */
  NPU_V_QUANT_Q8,     /* d(I8) = round(s0 / s), s per 32-block = amax/127, written to
                         src2 (aux) as dtS (dt2); fused prescale by s1[c] if src1 != 0 */
  NPU_V_LOGSOFTMAX,
  NPU_V_L2NORM,       /* d = s0 * rsqrt(sum(s0^2) + imm0)                           */
  NPU_V_CUMSUM,
  NPU_V_RANK1,        /* d[r,c] = imm0*s0[r,c] + s1[r]*s2[c]   (rs1/cs2 index vectors) */
  NPU_V_ROWDOT,       /* d[r]   = sum_c s0[r,c]*s1[c]   (matrix-vector, fp32)        */
  NPU_V_COLDOT,       /* d[c]   = sum_r s0[r,c]*s1[r]   (vector-matrix, fp32)        */
};

/* ------------------------------------------------------------ GATHER ----- *
 *  0 op   1 indirect  2 count  3 row_bytes  4 idx dtype (I32/I64)
 *  6,7 src  8,9 idx  10,11 dst  14 src row stride (bytes)  16 dst row stride
 * ------------------------------------------------------------ COPY2D ----- *
 *  0 op   1 indirect  2 rows   3 row_bytes
 *  6,7 src  10,11 dst  14 src row stride  16 dst row stride
 * ------------------------------------------------- SETR/LOADR/ADDR ------- *
 *  2 register index   6,7 imm64 / address
 */

typedef struct npu_desc {
  uint32_t s[NPU_DESC_WORDS];
} npu_desc_t;

static inline uint32_t npu_f2u(float f) { union { float f; uint32_t u; } x; x.f = f; return x.u; }
static inline float npu_u2f(uint32_t u) { union { float f; uint32_t u; } x; x.u = u; return x.f; }

static inline void npu_desc_set_addr(npu_desc_t *d, unsigned slot, uint64_t a) {
  d->s[slot] = (uint32_t)a;
  d->s[slot + 1] = (uint32_t)(a >> 32);
}
static inline uint64_t npu_desc_addr(const npu_desc_t *d, unsigned slot) {
  return (uint64_t)d->s[slot] | ((uint64_t)d->s[slot + 1] << 32);
}

#ifdef __cplusplus
}
#endif
#endif
