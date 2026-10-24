// Memory-system characterisation (FPGA vs RTL simulation): dependent-load latency over a buffer larger than the
// L2, CPU read / write bandwidth over 8 MB, and NPU COPY2D (read + write streams) over 8 MB.
#include "common.h"

#ifndef BIG_MB
#define BIG_MB 2   // 4x the default 512 KB L2; small enough for RTL simulation
#endif
#define BIG ((unsigned)BIG_MB << 20)
static uint8_t buf_a[BIG] __attribute__((aligned(4096)));
static uint8_t buf_b[BIG] __attribute__((aligned(4096)));
static npu_desc_t descs[2] __attribute__((aligned(64)));

int main(void) {
  enable_rocc();
  // pointer chase: one pointer per 4 KB page (at a varying 64 B line offset), a permutation over the 8 MB buffer
  const unsigned n = BIG / 4096;
  uint8_t *base = buf_a;
  unsigned idx = 0;
  for (unsigned i = 0; i < n; i++) {
    unsigned nxt = (idx + 1237) % n;   // 1237 is coprime with n (a power of two): visits every page once
    *(uint64_t *)(base + (size_t)idx * 4096 + (idx * 64) % 4096) = (uint64_t)(uintptr_t)(base + (size_t)nxt * 4096 + (nxt * 64) % 4096);
    idx = nxt;
  }
  // evict the chase lines from the L2: stream through the other buffer
  for (uint64_t *q = (uint64_t *)buf_b; q < (uint64_t *)(buf_b + BIG); q += 8) *q = 0;
  uint64_t *p = (uint64_t *)(base + 0);
  uint64_t t0 = rdcycle();
  for (unsigned i = 0; i < n; i++) p = (uint64_t *)*p;
  uint64_t t1 = rdcycle();
  printf("load latency (dependent, %u misses over %u MB): %lu cycles each (end %p)\n", n, BIG_MB,
         (unsigned long)((t1 - t0) / n), (void *)p);

  // CPU write bandwidth: 8 MB of 8-byte stores
  t0 = rdcycle();
  for (uint64_t *q = (uint64_t *)buf_b; q < (uint64_t *)(buf_b + BIG); q++) *q = (uint64_t)(uintptr_t)q;
  t1 = rdcycle();
  printf("cpu write: %lu cycles for %u MB (%lu B/kcycle)\n", (unsigned long)(t1 - t0), BIG_MB, (unsigned long)(1000ull * BIG / (t1 - t0)));
  // CPU read bandwidth
  uint64_t sum = 0;
  t0 = rdcycle();
  for (uint64_t *q = (uint64_t *)buf_a; q < (uint64_t *)(buf_a + BIG); q += 8) sum += *q;   // one load per 64 B line
  t1 = rdcycle();
  printf("cpu read (1 load / line): %lu cycles for %u MB (%lu B/kcycle) [%lx]\n", (unsigned long)(t1 - t0), BIG_MB,
         (unsigned long)(1000ull * BIG / (t1 - t0)), (unsigned long)sum);

  // NPU COPY2D 8 MB a -> b (64 rows of 128 KB)
  npu_d_copy2d(&descs[0], 64, BIG / 64, buf_a, buf_b, BIG / 64, BIG / 64);
  t0 = rdcycle();
  npu_exec(descs, 1);
  uint64_t st = npu_fence_sync();
  t1 = rdcycle();
  CHECK(st == 0, "copy status %lx", (unsigned long)st);
  CHECK(memcmp(buf_a + BIG - 4096, buf_b + BIG - 4096, 4096) == 0, "copy data");
  printf("npu copy2d %u MB: %lu cycles (%lu B/kcycle each way)\n", BIG_MB, (unsigned long)(t1 - t0), (unsigned long)(1000ull * BIG / (t1 - t0)));
  printf(g_fail ? "TEST FAILED\n" : "TEST PASSED\n");
  return g_fail;
}
