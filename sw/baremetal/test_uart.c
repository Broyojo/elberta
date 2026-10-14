// UART throughput probe: 100 chars through the SiFive UART at the divisor OpenSBI derives from current-speed.
#include "common.h"
#define UART 0x10020000ul
#define R(o) (*(volatile uint32_t *)(UART + (o)))
int main(void) {
  unsigned div = 500000000u / 3686400u;  // pbus clock / baud, as OpenSBI computes it
  R(0x18) = div;  // div
  R(0x08) = 1;    // txctrl: txen, 1 stop bit
  uint64_t t0 = rdcycle();
  for (int i = 0; i < 100; i++) {
    while ((int32_t)R(0x00) < 0);  // txdata.full
    R(0x00) = 'a' + i % 26;
  }
  while ((int32_t)R(0x00) < 0);
  uint64_t t1 = rdcycle();
  printf("\nuart: 100 chars in %lu core cycles (div %u)\n", (unsigned long)(t1 - t0), div);
  printf("TEST PASSED\n");
  return 0;
}
