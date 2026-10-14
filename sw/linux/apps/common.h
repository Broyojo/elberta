/* Linux user-space shim for the bare-metal NPU tests: same instructions,
 * executed from U-mode (the kernel grants sstatus.XS). */
#ifndef BM_COMMON_H
#define BM_COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "npu_rocc.h"
#include "npu_desc.h"
#include <sys/mman.h>
/* The NPU walks the page tables but cannot fault pages in (no page-request
 * interface), so NPU-visible memory must be resident: pin everything. */
__attribute__((constructor)) static void npu_pin_memory(void) {
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) perror("mlockall");
}
static inline uint64_t rdcycle(void) { uint64_t c; asm volatile("rdcycle %0" : "=r"(c)); return c; }
static inline void enable_rocc(void) {}
static inline uint64_t npu_fence_sync(void) { uint64_t r = npu_fence(); asm volatile("addi %0, %0, 0" : "+r"(r)); return r; }
static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)
#endif
