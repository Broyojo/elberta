#ifndef BM_COMMON_H
#define BM_COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "npu_rocc.h"
#include "npu_desc.h"

static inline uint64_t rdcycle(void) { uint64_t c; asm volatile("rdcycle %0" : "=r"(c)); return c; }
static inline void enable_rocc(void) { asm volatile("csrs mstatus, %0" ::"r"(3ul << 15)); }
/* npu.fence whose result is consumed before returning, so that a following
 * rdcycle cannot issue before the NPU has really finished (RoCC writeback is
 * non-blocking on Rocket). */
static inline uint64_t npu_fence_sync(void) {
  uint64_t r = npu_fence();
  asm volatile("addi %0, %0, 0" : "+r"(r));
  return r;
}
static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)
#endif
