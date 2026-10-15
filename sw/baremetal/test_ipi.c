// Self-IPI through the CLINT: write msip[0] with mie.MSIE and mstatus.MIE set; the hart must take a
// machine software interrupt (this is how OpenSBI delivers Linux's IPIs, including IPIs to self).
#include "common.h"
#define MSIP0 (*(volatile uint32_t *)0x02000000ul)
static volatile int taken;
static volatile uint64_t cause;
__attribute__((interrupt("machine"), aligned(4))) static void handler(void) {
  uint64_t c; asm volatile("csrr %0, mcause" : "=r"(c));
  cause = c;
  MSIP0 = 0;
  taken++;
}
int main(void) {
  uint64_t old; asm volatile("csrr %0, mtvec" : "=r"(old));
  asm volatile("csrw mtvec, %0" ::"r"((uint64_t)handler));
  asm volatile("csrs mie, %0" ::"r"(1ul << 3));
  asm volatile("csrs mstatus, %0" ::"r"(1ul << 3));
  for (int i = 0; i < 3; i++) {
    int before = taken;
    MSIP0 = 1;
    uint64_t t0 = rdcycle();
    while (taken == before && rdcycle() - t0 < 100000);
    printf("ipi %d: %s after %lu cycles, mcause %lx\n", i, taken > before ? "taken" : "NOT taken",
           (unsigned long)(rdcycle() - t0), (unsigned long)cause);
  }
  // WFI wake-up by a self-IPI raised just before WFI
  asm volatile("csrc mstatus, %0" ::"r"(1ul << 3));
  MSIP0 = 1;
  asm volatile("wfi");
  asm volatile("csrs mstatus, %0" ::"r"(1ul << 3));
  printf("wfi with pending msip: returned, taken=%d\n", taken);
  asm volatile("csrc mstatus, %0" ::"r"(1ul << 3));
  asm volatile("csrw mtvec, %0" ::"r"(old));
  printf(taken >= 4 ? "TEST PASSED\n" : "TEST FAILED\n");
  return 0;
}
