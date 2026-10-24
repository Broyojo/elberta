/* Xnpu custom instructions (RISC-V custom-0, RoCC encoding).
 *   funct3 = {xd, xs1, xs2}.  See npu/include/npu_isa.h for semantics.
 * On non-RISC-V hosts these resolve to the functional model (host emulation),
 * see npu_host.c. */
#ifndef NPU_ROCC_H
#define NPU_ROCC_H
#include <stdint.h>
#include "npu_isa.h"

#if defined(__riscv)

static inline void npu_exec(const void *descs, uint64_t n) {
  asm volatile(".insn r CUSTOM_0, 3, 0, x0, %0, %1" ::"r"(descs), "r"(n) : "memory");
}
static inline void npu_setr(unsigned idx, uint64_t v) {
  asm volatile(".insn r CUSTOM_0, 3, 1, x0, %0, %1" ::"r"(v), "r"((uint64_t)idx) : "memory");
}
static inline uint64_t npu_getr(unsigned idx) {
  uint64_t r;
  asm volatile(".insn r CUSTOM_0, 6, 2, %0, %1, x0" : "=r"(r) : "r"((uint64_t)idx) : "memory");
  return r;
}
/* npu.fence returns once all earlier NPU work is done, but a RoCC instruction does not stall the hart: Rocket only
 * waits for rd when a later instruction reads it.  The mv reads rd at once, so the hart waits for the reply here;
 * the fence then orders the hart's later loads and stores after it.  (Without the mv, Cmd::submit freed scratch and
 * constants while the NPU still read them and callers read results before the last lines were written: PyTorch on
 * the FPGA SoC, 6 of 27 bit-exactness kernels wrong, results correct up to a timing-dependent element.) */
static inline uint64_t npu_fence(void) {
  uint64_t r;
  asm volatile(".insn r CUSTOM_0, 4, 3, %0, x0, x0\n\tmv %0, %0\n\tfence rw, rw" : "=r"(r)::"memory");
  return r;
}
static inline uint64_t npu_status(void) {
  uint64_t r;
  asm volatile(".insn r CUSTOM_0, 4, 4, %0, x0, x0" : "=r"(r)::"memory");
  return r;
}
static inline void npu_cfg(unsigned key, uint64_t v) {
  asm volatile(".insn r CUSTOM_0, 3, 5, x0, %0, %1" ::"r"(v), "r"((uint64_t)key) : "memory");
}
static inline uint64_t npu_perf(unsigned idx) {
  uint64_t r;
  asm volatile(".insn r CUSTOM_0, 6, 6, %0, %1, x0" : "=r"(r) : "r"((uint64_t)idx) : "memory");
  return r;
}
#else
#ifdef __cplusplus
extern "C" {
#endif
void npu_exec(const void *descs, uint64_t n);
void npu_setr(unsigned idx, uint64_t v);
uint64_t npu_getr(unsigned idx);
uint64_t npu_fence(void);
uint64_t npu_status(void);
void npu_cfg(unsigned key, uint64_t v);
uint64_t npu_perf(unsigned idx);
#ifdef __cplusplus
}
#endif
#endif
#endif
