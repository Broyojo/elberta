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
static inline uint64_t npu_fence(void) {
  uint64_t r;
  asm volatile(".insn r CUSTOM_0, 4, 3, %0, x0, x0" : "=r"(r)::"memory");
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
