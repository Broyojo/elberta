/* Descriptor builders (C mirror of sw/pynpu/pynpu/desc.py). */
#ifndef NPU_DESC_H
#define NPU_DESC_H
#include <stdint.h>
#include <string.h>
#include "npu_isa.h"

static inline void npu_d_init(npu_desc_t *d, unsigned op, unsigned flags, unsigned x) {
  memset(d, 0, sizeof(*d));
  d->s[0] = (op & 0xff) | ((flags & 0xff) << 8) | ((x & 0xffff) << 16);
}
static inline void npu_d_indirect(npu_desc_t *d, unsigned slot, unsigned preg) {
  d->s[1] |= 1u << slot;
  d->s[slot] = preg;
}
static inline void npu_d_copy2d(npu_desc_t *d, uint64_t rows, uint64_t row_bytes, const void *src, void *dst,
                                uint32_t src_rs, uint32_t dst_rs) {
  npu_d_init(d, NPU_OP_COPY2D, 0, 0);
  d->s[2] = (uint32_t)rows; d->s[3] = (uint32_t)row_bytes;
  npu_desc_set_addr(d, 6, (uint64_t)(uintptr_t)src);
  npu_desc_set_addr(d, 10, (uint64_t)(uintptr_t)dst);
  d->s[14] = src_rs; d->s[16] = dst_rs;
}
static inline void npu_d_gather(npu_desc_t *d, uint64_t count, uint64_t row_bytes, const void *src, const void *idx,
                                unsigned idx_dt, void *dst, uint32_t src_rs, uint32_t dst_rs) {
  npu_d_init(d, NPU_OP_GATHER, 0, 0);
  d->s[2] = (uint32_t)count; d->s[3] = (uint32_t)row_bytes; d->s[4] = idx_dt;
  npu_desc_set_addr(d, 6, (uint64_t)(uintptr_t)src);
  npu_desc_set_addr(d, 8, (uint64_t)(uintptr_t)idx);
  npu_desc_set_addr(d, 10, (uint64_t)(uintptr_t)dst);
  d->s[14] = src_rs; d->s[16] = dst_rs;
}
static inline void npu_d_reg(npu_desc_t *d, unsigned op, unsigned preg, uint64_t imm_or_addr) {
  npu_d_init(d, op, 0, 0);
  d->s[2] = preg;
  npu_desc_set_addr(d, 6, imm_or_addr);
}
/* wait until *(uint64_t*)addr >= P[preg] (wrap-safe); re-read every `interval` cycles, at most `max_polls` reads (0 = no limit) */
static inline void npu_d_waitr(npu_desc_t *d, unsigned preg, const volatile void *addr, uint32_t interval, uint32_t max_polls) {
  npu_d_reg(d, NPU_OP_WAITR, preg, (uint64_t)(uintptr_t)addr);
  d->s[3] = interval; d->s[4] = max_polls;
}
typedef struct {
  unsigned M, N, K, batch;
  const void *A, *SA, *B, *SB, *bias;
  void *C;
  unsigned dtA, dtB, dtC, dtS, flags;
  uint32_t lda, ldb, ldc, ldsa, ldsb;
  uint32_t bsA, bsB, bsC, bsSA, bsSB, bdiv;
  float alpha, beta;
  uint32_t sstride;  /* per-batch alpha/beta vector stride (NPU_GF_ALPHA_VEC/BETA_VEC; vector at `bias`) */
} npu_gemm_args_t;
static inline void npu_d_gemm(npu_desc_t *d, const npu_gemm_args_t *g) {
  npu_d_init(d, NPU_OP_GEMM, g->flags, g->dtA | g->dtB << 4 | g->dtC << 8 | g->dtS << 12);
  d->s[2] = g->M; d->s[3] = g->N; d->s[4] = g->K; d->s[5] = g->batch ? g->batch : 1;
  npu_desc_set_addr(d, 6, (uint64_t)(uintptr_t)g->A);
  npu_desc_set_addr(d, 8, (uint64_t)(uintptr_t)g->SA);
  npu_desc_set_addr(d, 10, (uint64_t)(uintptr_t)g->B);
  npu_desc_set_addr(d, 12, (uint64_t)(uintptr_t)g->SB);
  npu_desc_set_addr(d, 14, (uint64_t)(uintptr_t)g->C);
  d->s[16] = g->lda; d->s[17] = g->ldb; d->s[18] = g->ldc; d->s[19] = g->ldsa; d->s[20] = g->ldsb;
  d->s[21] = g->bsA; d->s[22] = g->bsB; d->s[23] = g->bsC; d->s[24] = g->bsSA; d->s[25] = g->bsSB;
  npu_desc_set_addr(d, 26, (uint64_t)(uintptr_t)g->bias);
  d->s[28] = npu_f2u(g->alpha);  /* callers set alpha explicitly (0 is legal) */
  d->s[29] = npu_f2u(g->beta);
  d->s[30] = g->bdiv ? g->bdiv : 1;
  d->s[31] = g->sstride;
}
typedef struct {
  unsigned fn, rows, cols, batch;
  const void *src0, *src1, *src2, *prog;
  void *dst;
  unsigned dt0, dt1, dt2, dtD;
  int32_t rs0, rs1, rs2, rsD, cs0, cs1, cs2, csD;
  uint32_t bs0, bs1, bs2, bsD;
  float imm0, imm1, imm2, imm3;
} npu_vec_args_t;
static inline void npu_d_vec(npu_desc_t *d, const npu_vec_args_t *v) {
  npu_d_init(d, NPU_OP_VEC, 0, v->dt0 | v->dt1 << 4 | v->dtD << 8 | v->dt2 << 12);
  d->s[2] = v->rows; d->s[3] = v->cols; d->s[4] = v->fn; d->s[5] = v->batch ? v->batch : 1;
  npu_desc_set_addr(d, 6, (uint64_t)(uintptr_t)v->src0);
  npu_desc_set_addr(d, 8, (uint64_t)(uintptr_t)v->src1);
  npu_desc_set_addr(d, 10, (uint64_t)(uintptr_t)v->dst);
  npu_desc_set_addr(d, 12, (uint64_t)(uintptr_t)v->src2);
  d->s[14] = (uint32_t)v->rs0; d->s[15] = (uint32_t)v->rs1; d->s[16] = (uint32_t)v->rsD; d->s[17] = (uint32_t)v->rs2;
  d->s[18] = (uint32_t)v->cs0; d->s[19] = (uint32_t)v->cs1; d->s[20] = (uint32_t)v->csD; d->s[21] = (uint32_t)v->cs2;
  d->s[22] = npu_f2u(v->imm0); d->s[23] = npu_f2u(v->imm1); d->s[24] = npu_f2u(v->imm2); d->s[29] = npu_f2u(v->imm3);
  d->s[25] = v->bs0; d->s[26] = v->bs1; d->s[27] = v->bsD; d->s[28] = v->bs2;
  npu_desc_set_addr(d, 30, (uint64_t)(uintptr_t)v->prog);
}
#endif
