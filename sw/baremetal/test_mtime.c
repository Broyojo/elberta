// Ratio of core cycles to CLINT mtime ticks (the timebase the kernel is told about must match).
#include "common.h"
#define MTIME (*(volatile uint64_t *)0x0200bff8ul)
int main(void) {
  uint64_t t0 = MTIME, c0 = rdcycle();
  while (rdcycle() - c0 < 2000000);
  uint64_t t1 = MTIME, c1 = rdcycle();
  printf("mtime: %lu ticks in %lu cycles (%lu cycles/tick)\n", (unsigned long)(t1 - t0), (unsigned long)(c1 - c0),
         (unsigned long)((c1 - c0) / (t1 - t0 ? t1 - t0 : 1)));
  printf("TEST PASSED\n");
  return 0;
}
