#include "common.h"
int main(void) {
  printf("hello from rocket\n");
  enable_rocc();
  printf("rocc enabled\n");
  npu_setr(3, 42);
  printf("setr done\n");
  uint64_t v = npu_getr(3);
  printf("getr = %lu\n", (unsigned long)v);
  return v == 42 ? 0 : (int)(v & 0x3f) + 64;
}
