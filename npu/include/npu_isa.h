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
/* funct7 values for custom-0.  Rocket decodes only funct3 in {000,010,011,100,
 * 110,111} (xs2 implies xs1), so single-operand reads take their index in rs1. */
enum npu_funct {
  NPU_F_EXEC   = 0, /* rs1 = descriptor VA, rs2 = count. Async; stalls only if queue full. */
  NPU_F_SETR   = 1, /* rs1 = value, rs2 = P-register index. Ordered with EXEC stream.     */
  NPU_F_GETR   = 2, /* rd  = P[rs1] after all earlier work completed.                     */
  NPU_F_FENCE  = 3, /* rd  = error status after all earlier work completed (0 = ok).      */
  NPU_F_STATUS = 4, /* rd  = {err[63:48], busy[32], outstanding[31:0]} (non-blocking).     */
  NPU_F_CFG    = 5, /* rs1 = value, rs2 = key (see npu_cfg_key).                           */
  NPU_F_PERF   = 6, /* rd  = performance counter rs1 (see npu_perf_ctr).                   */
};

enum npu_cfg_key { NPU_CFG_CTRL = 0, NPU_CFG_PERF_RESET = 1, NPU_CFG_TLB_FLUSH = 2 };

enum npu_perf_ctr {
  NPU_PERF_CYCLES_BUSY = 0,
  NPU_PERF_BYTES_RD    = 1,
  NPU_PERF_BYTES_WR    = 2,
  NPU_PERF_MACS        = 3, /* int MACs (BF16 MACs counted in NPU_PERF_FMACS); the functional model counts the
                               * descriptor's MACs, the RTL the MXU slots it issued (M padded to whole m-tiles) */
  NPU_PERF_FMACS       = 4,
  NPU_PERF_VEC_ELEMS   = 5,
  NPU_PERF_DESCS       = 6,
  NPU_PERF_TLB_MISSES  = 7,
  NPU_PERF_NUM         = 8,
  NPU_PERF_CAPS        = 15, /* read-only capability word (not a counter), see npu_caps_* below */
};

/* npu.perf NPU_PERF_CAPS: {magic 0x4E50 [63:48], GEMM skips empty column groups [35], VXU LD / ST row offsets [34], GEMM A stored K x M [33], GEMM K split in hardware [32], vector lanes [31:24],
 * MXU nt [23:16], MXU mt [15:8], log2(A-buffer bytes per row) [7:0]}.  Hardware without it returns a counter
 * or 0 (no magic).  With the K-split bit a GEMM whose A row exceeds the A buffer runs as K chunks of whole
 * A buffers (each drained before the next; later chunks accumulate onto C with beta 1, without the bias or
 * a beta vector), so K is limited only by its 32-bit slot -- also when it comes from a P-register. */
#define NPU_CAPS_MAGIC 0x4E50ull
#define NPU_CAPS_KSPLIT (1ull << 32)
#define NPU_CAPS_AKM (1ull << 33) /* GEMM A operand stored K x M (NPU_GF_A_KM) */
#define NPU_CAPS_LDOFF (1ull << 34) /* VXU LD / ST flag bit2: element offset + (const & 15) x cols */
#define NPU_CAPS_GSKIP (1ull << 35) /* GEMM: a narrow N over several row tiles issues no empty column groups (timing only) */
#define NPU_CAPS_VENG_SHIFT 40 /* bits 43:40: VXU engines - 1; see NPU_VF_ASYNC */
static inline unsigned npu_caps_vengines(unsigned long long caps) {
  return (caps >> 48) == NPU_CAPS_MAGIC ? 1 + (unsigned)((caps >> NPU_CAPS_VENG_SHIFT) & 15) : 1;
}
static inline unsigned long long npu_caps_make(unsigned abuf_log2, unsigned mt, unsigned nt, unsigned lanes,
                                               int ksplit, int akm, int ldoff, int gskip) {
  return (NPU_CAPS_MAGIC << 48) | (ksplit ? NPU_CAPS_KSPLIT : 0) | (akm ? NPU_CAPS_AKM : 0) | (ldoff ? NPU_CAPS_LDOFF : 0) |
         (gskip ? NPU_CAPS_GSKIP : 0) |
         ((unsigned long long)(lanes & 0xff) << 24) |
         ((nt & 0xff) << 16) | ((mt & 0xff) << 8) | (abuf_log2 & 0xff);
}
/* A-buffer bytes per row (the longest GEMM A row: K * elemsize(A)), or 0 when caps carries no magic */
static inline unsigned long long npu_caps_abuf_bytes(unsigned long long caps) {
  return (caps >> 48) == NPU_CAPS_MAGIC && (caps & 0xff) < 32 ? 1ull << (caps & 0xff) : 0;
}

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
  NPU_OP_WAITR   = 0x06, /* wait until (int64)(*(uint64_t*)addr(s6..s7) - P[s2]) >= 0  */
  NPU_OP_GEMM    = 0x10,
  NPU_OP_VEC     = 0x20,
  NPU_OP_GATHER  = 0x30, /* dst[i,:] = src[idx[i],:]  (embedding lookup)            */
  NPU_OP_COPY2D  = 0x31, /* strided 2-D byte copy (KV-cache append, transposes)      */
};

/* WAITR: cross-NPU / CPU-to-NPU synchronisation inside a command buffer.  The
 * word is re-read every s3 cycles (0 = 32) until it has reached the target
 * P[s2] (wrap-safe signed difference), e.g. a counter that other NPU tiles bump
 * with STORER after their part of a tensor-parallel layer.  s4 = maximum number
 * of reads (0 = unbounded); when it runs out the wait ends with error bit
 * NPU_ERR_WAIT_TIMEOUT and execution continues.  Earlier descriptors complete
 * (and their writes are acknowledged) before the first read. */
enum npu_err_bits {
  NPU_ERR_OPCODE = 1, NPU_ERR_ENGINE = 2, NPU_ERR_FAULT = 4, NPU_ERR_WAIT_TIMEOUT = 8,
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
 *  A missing scale pointer (0) means scale 1.0.  FP mode (A,B in F32/BF16/F16):
 *     acc = fma(a_k, b_k, acc) sequentially over ascending k (no scales).
 *  g(b) = b / bdiv  (bdiv = slot 30, 0 treated as 1): grouped-query attention.
 *  Limits (else NPU_ERR_ENGINE): 0 < K, C float, scales float or NPU_DT_NONE.  K * elemsize(A) above the A-buffer
 *  row (NpuParams.abufBytes, 16 KiB in the product configurations) runs as K chunks (NPU_CAPS_KSPLIT); NPUs
 *  without that bit reject it and libnpu splits it in software.
 * Slots:
 *  0 op|flags|(dtA | dtB<<4 | dtC<<8 | dtS<<12)
 *  1 indirect mask   2 M   3 N   4 K   5 batch
 *  6,7 A   8,9 SA   10,11 B   12,13 SB   14,15 C
 *  16 lda 17 ldb 18 ldc 19 ldsa 20 ldsb   (bytes)
 *  21 bsA 22 bsB 23 bsC 24 bsSA 25 bsSB  (batch strides, bytes)
 *  26,27 bias (fp32[N]) or 0      28 alpha(f32)   29 beta(f32)
 *  30 bdiv  31 per-batch scale stride (bytes; 0 = 4)
 *  With NPU_GF_ALPHA_VEC / NPU_GF_BETA_VEC, slots 26,27 instead address a per-batch scale vector (no bias):
 *  alpha (resp. beta) of batch b = fp32 at [26,27] + b * stride (e.g. a per-head decay for a recurrent state).
 */
enum npu_gemm_flags {
  NPU_GF_B_KN      = 1 << 0, /* B stored K x N (else N x K) */
  NPU_GF_ACCUM     = 1 << 1, /* beta applies (read-modify-write C) */
  NPU_GF_SB_ROW    = 1 << 2, /* SB is one scale per row n (per-channel), not per block */
  NPU_GF_SA_ROW    = 1 << 3, /* SA is one scale per row m (per-token), not per block */
  NPU_GF_ALPHA_VEC = 1 << 4, /* alpha per batch from the vector at slots 26,27 (stride slot 31) */
  NPU_GF_BETA_VEC  = 1 << 5, /* beta per batch from that vector (both flags: the same value for both) */
  NPU_GF_A_KM      = 1 << 6, /* A stored K x M (row k at A + k * lda, M contiguous elements): float A, no SA, K within
                                one A buffer (NPU_CAPS_AKM).  E.g. a rank-K update S += X^T Y from X, Y both K x .  */
};

/* -------------------------------------------------------------- VEC ------ *
 * The vector unit (VXU) runs a *microprogram* over a [rows x cols] view (per
 * batch) of up to three input streams and two output streams.  Element (r,c)
 * of stream X lives at  X + b*bsX + r*rsX + c*csX*elemsize(dtX)
 * (rsX in bytes; csX in elements, 0 = broadcast, 1 = contiguous; other values
 * are rejected with NPU_ERR_ENGINE, by the RTL and the functional model).
 * Streams: in0 = src0, in1 = src1, in2 / out1 = src2 (aux), out0 = dst.
 * Slots:
 *  0 op|flags|(dt0 | dt1<<4 | dtD<<8 | dt2<<12)
 *  1 indirect   2 rows   3 cols   4 fn (library id, informational)   5 batch
 *  6,7 src0  8,9 src1  10,11 dst  12,13 src2/aux
 *  14 rs0 15 rs1 16 rsD 17 rs2      (row strides, bytes)
 *  18 cs0 19 cs1 20 csD 21 cs2      (col strides, elements)
 *  22 imm0(f32) 23 imm1(f32) 24 imm2(f32) 29 imm3(f32)
 *  25 bs0 26 bs1 27 bsD 28 bs2      (batch strides, bytes)
 *  30,31 microprogram address: a 1 KB block of NPU_UPROG_MAX 64-bit uops (the
 *        VXU fetches the whole block; unused uops may be anything).  Programs are
 *        immutable while in use: the VXU may keep the last program resident and
 *        skip refetching it (software never rewrites a program in place; a new
 *        program is placed at a new address).
 *
 * Execution model.  For each batch b and row r the program runs from uop 0.
 * PASS..ENDPASS brackets a loop over the row in chunks of NPU_VCHUNK
 * elements (chunk i covers elements [i*C, i*C+C) of the pass range).  Vector
 * registers hold NPU_VCHUNK 32-bit values; lanes past the end of the range
 * are invalid: LD writes 0 there, ST does not write them, and reductions
 * ignore them.  Lanes of a vreg beyond the valid range of the chunk that wrote
 * it are UNDEFINED when read in a later chunk (implementations may trap).  A
 * descriptor must not read memory it writes itself (in2/out1 alias; prefetching
 * implementations read ahead).  LD from an absent stream (address 0) yields 0; ST to an absent
 * stream is dropped.  ST flag bit0 adds cols/2 to the element offset (also LD); LD / ST flag bit2 adds
 * (uop const & 15) x cols (NPU_CAPS_LDOFF: row t + j of a [rows][cols] block read or written as part of one row);
 * ST flag bit1 (seg32) stores lanes [0, ceil(valid/32)) at element offset
 * chunk_base/32 (block-scale output).  Scalar registers persist for the row
 * and are reset to 0 at row start.  All arithmetic is IEEE-754 binary32, RNE, subnormal outputs
 * flushed to zero (FTZ) only where stated (LDEXP); FMA is fused.  NaN results of
 * arithmetic uops are the canonical qNaN 0x7fc00000 (RISC-V rule); MOV, ABS, NEG,
 * COPYSIGN and SEL are bitwise.  Same for GEMM outputs.
 * Chunk reductions use a pairwise tree over the 256 lanes in index order
 * (invalid lanes = identity), then combine into the scalar: s = op(s, tree).
 *
 * uop (64 bit):  [7:0] opc  [12:8] d  [17:13] a  [22:18] b  [27:23] c
 *                [31:28] flags  [63:32] const (f32 bits or int)
 * Operand selectors (5 bit): 0-15 v0-v15; 16-19 imm0..imm3 (descriptor);
 *  20 uop const; 21 row index r; 22 cols; 23 batch index; 24-31 s0-s7.
 */
/* VEC flags (slot 0 bits 15:8).  NPU_VF_ASYNC: the sequencer moves on as soon as a VXU engine has taken this
 * descriptor (NPU_CAPS_VENG_SHIFT engines side by side).  The descriptors run in any overlap, so they must touch
 * disjoint memory (e.g. different rows of one op).  Only VEC, SETR, ADDR, NOP and BARRIER descriptors overlap them; a VEC
 * descriptor without the flag and every other opcode runs after them, and sees all their writes. */
#define NPU_VF_ASYNC_BIT 0
#define NPU_VF_ASYNC (1u << NPU_VF_ASYNC_BIT)
#define NPU_VCHUNK 256
#define NPU_UPROG_MAX 128
#define NPU_VREGS 16
#define NPU_SREGS 8
enum npu_uop_opc {
  NPU_U_END = 0x00,     /* end of row                                          */
  NPU_U_PASS = 0x01,    /* begin chunk loop. const: 0 = [0,cols), 1 = [0,cols/2), 2 = [0,ceil(cols/32)), 3 = [0,1) */
  NPU_U_ENDPASS = 0x02, /* next chunk, or fall through when the range is done   */
  NPU_U_WFENCE = 0x03,  /* memory fence: LDs after it see every ST before it in this descriptor.
                           Without it a descriptor must not read memory it writes (the VXU
                           prefetches loads ahead of execution).                              */
  NPU_U_LD = 0x10,      /* vd = in-stream[a] chunk; flags bit0: +cols/2 offset   */
  NPU_U_ST = 0x11,      /* out-stream[d] chunk = va; flags bit0: +cols/2 offset   */
  NPU_U_ADD = 0x20,     /* d = a + b              */
  NPU_U_SUB = 0x21,     /* d = a - b              */
  NPU_U_MUL = 0x22,     /* d = a * b              */
  NPU_U_FMA = 0x23,     /* d = a * b + c (fused)  */
  NPU_U_FNMA = 0x24,    /* d = c - a * b (fused)  */
  NPU_U_MAX = 0x25,     /* d = max(a,b) (NaN if either NaN) */
  NPU_U_MIN = 0x26,
  NPU_U_CMPGT = 0x27,   /* d = a > b ? 1.0 : 0.0  */
  NPU_U_CMPEQ = 0x28,
  NPU_U_SEL = 0x29,     /* d = a != 0 ? b : c     */
  NPU_U_ABS = 0x2a,
  NPU_U_NEG = 0x2b,
  NPU_U_FLOOR = 0x2c,   /* exact                  */
  NPU_U_TRUNC = 0x2d,
  NPU_U_RNE = 0x2e,     /* round to nearest-even integer value */
  NPU_U_LDEXP = 0x2f,   /* d = a * 2^int(b), b integer-valued; FTZ, overflow -> inf */
  NPU_U_GETEXP = 0x30,  /* d = unbiased exponent of a as f32 (a normal, >0)        */
  NPU_U_GETMANT = 0x31, /* d = a with exponent forced to 0 (in [1,2))            */
  NPU_U_TBLRCP = 0x32,  /* d = seed 1/a   (7-bit mantissa table)                  */
  NPU_U_TBLRSQ = 0x33,  /* d = seed 1/sqrt(a) (exp parity + 6-bit mantissa table) */
  NPU_U_IOTA = 0x34,    /* d[i] = element index within the row (f32)            */
  NPU_U_MOV = 0x35,     /* d = a                  */
  NPU_U_ISNAN = 0x36,   /* d = a != a             */
  NPU_U_COPYSIGN = 0x37,/* d = |a| with sign of b */
  NPU_U_RNDDT = 0x38,   /* d = f32(round_RNE_to_dtype(dt2, a)) (scale rounding) */
  NPU_U_EXP2 = 0x39,    /* d = 2^a: X = floor(a*2^30), n = X>>30, f = X mod 2^30; 2^f = 64-entry table
                           T[f>>24] * (1 + u + u^2/2 + u^3/6), u = (f mod 2^24)*ln2/2^30, fixed point
                           (exact integer spec: vxu_ops.h exp2_hw); a >= 128 -> +inf, n < -126 -> +0 */
  NPU_U_RSUM = 0x40,    /* s_d = s_d + tree_sum(a)                              */
  NPU_U_RMAX = 0x41,    /* s_d = max(s_d, tree_max(a)); s_d initialised by SET  */
  NPU_U_RMIN = 0x42,
  NPU_U_RARGMAX = 0x43, /* s_d,s_d+1 = running (max, first index of max)         */
  NPU_U_RARGMIN = 0x44,
  NPU_U_SEG32MAX = 0x45,/* d[j] = max_{i<32} a[32j+i] over valid lanes, j < 8     */
  NPU_U_EXPAND32 = 0x46,/* d[i] = a[i/32]                                       */
  NPU_U_SCAN = 0x47,    /* d = inclusive prefix sum of a (sequential) + s_c; s_c = last */
  NPU_U_SET = 0x50,     /* s_d = operand a (scalar or lane 0 of vreg)           */
  NPU_U_RMUL = 0x51,    /* s_d = s_d * tree_prod(a)                             */
};
#define NPU_UOP(opc, d, a, b, c, fl, k)                                                     \
  ((uint64_t)(opc) | ((uint64_t)(d) << 8) | ((uint64_t)(a) << 13) | ((uint64_t)(b) << 18) | \
   ((uint64_t)(c) << 23) | ((uint64_t)(fl) << 28) | ((uint64_t)(uint32_t)(k) << 32))
enum npu_uop_sel { NPU_SEL_IMM0 = 16, NPU_SEL_CONST = 20, NPU_SEL_ROW = 21, NPU_SEL_COLS = 22,
                   NPU_SEL_BATCH = 23, NPU_SEL_S0 = 24 };

/* library programs (fn ids); the runtime's program library provides them */
enum npu_vec_fn {
  NPU_V_COPY = 0,   /* d = s0 (with dtype conversion)              */
  NPU_V_ADD,        /* d = s0 + imm0*s1                            */
  NPU_V_SUB,        /* d = s0 - s1                                 */
  NPU_V_MUL,        /* d = s0 * s1                                 */
  NPU_V_DIV,        /* d = s0 * rcp(s1)  (<= 1 ulp)                */
  NPU_V_MAX,
  NPU_V_MIN,
  NPU_V_FMA,        /* d = s0 * s1 + s2                            */
  NPU_V_AXPBY,      /* d = imm0*s0 + imm1                          */
  NPU_V_EXP,
  NPU_V_LOG,
  NPU_V_SQRT,
  NPU_V_RSQRT,
  NPU_V_RECIP,
  NPU_V_TANH,
  NPU_V_SIGMOID,
  NPU_V_SILU,
  NPU_V_GELU,       /* erf form                                    */
  NPU_V_GELU_TANH,
  NPU_V_RELU,
  NPU_V_ABS,
  NPU_V_NEG,
  NPU_V_SOFTPLUS,
  NPU_V_SWIGLU,     /* d = silu(s0) * s1                           */
  NPU_V_GEGLU,      /* d = gelu_tanh(s0) * s1                      */
  NPU_V_POW,        /* d = s0 ^ s1  (s0 > 0)                       */
  NPU_V_CMP_GT,
  NPU_V_CMP_EQ,
  NPU_V_WHERE,      /* d = s0 != 0 ? s1 : s2                       */
  NPU_V_SIN,
  NPU_V_COS,
  NPU_V_ERF,
  NPU_V_FLOOR,
  NPU_V_TRUNC,
  NPU_V_SOFTCAP,    /* d = imm0 * tanh(s0 / imm0)                  */
  NPU_V_POWS,       /* d = s0 ^ imm0                               */
  NPU_V_SUBR,       /* d = s1 - s0  (rsub)                         */
  NPU_V_RSUM = 64,  /* d[r] = imm0 * sum_c s0   (imm0 = 0 -> 1)    */
  NPU_V_RMAX,
  NPU_V_RMIN,
  NPU_V_RARGMAX,    /* d (I32/I64) = first argmax_c s0             */
  NPU_V_RSUMSQ,
  NPU_V_RDOT,       /* d[r] = sum_c s0*s1 (s1 indexed by row and col) */
  NPU_V_RARGMIN,
  NPU_V_RPROD,
  NPU_V_SOFTMAX = 96, /* d = softmax(x), x = imm0*s0 + s2, masked (-inf) where
                         c > r + imm2 when imm2 >= 0 (causal with offset)          */
  NPU_V_RMSNORM,      /* d = s0 * rsqrt(sumsq*imm3 + imm0) * (s1 + imm1); imm3 = 1/cols */
  NPU_V_LAYERNORM,    /* d = (s0-mean)*rsqrt(var+imm0) * s1 + s2 ; imm3 = 1/cols    */
  NPU_V_ROPE,         /* half-split (NeoX) rotary over `cols` dims; s1 = cos, s2 = sin
                         [rows x cols/2].  Interleaved layouts are permuted offline.  */
  NPU_V_QUANT_Q8,     /* d(I8) = clamp(rne(x * rcp(s)), +-127), x = s0 (* s1 if given),
                         s = round_dtS(amax32 * (1/127)); scales -> out1 (src2, dt2)  */
  NPU_V_LOGSOFTMAX,
  NPU_V_L2NORM,       /* d = s0 * rsqrt(sumsq + imm0)                               */
  NPU_V_CUMSUM,
  NPU_V_RANK1,        /* d[r,c] = imm0*s0[r,c] + s1[r]*s2[c]  (s1: cs1=0 per row)   */
  NPU_V_ROWDOT,       /* d[r]   = sum_c s0[r,c]*s1[c]          (s1: rs1=0)          */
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
