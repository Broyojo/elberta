// Frontend, P-registers, COPY2D, GATHER, command-buffer indirection, STORER.
#include "common.h"

static uint8_t src[4096] __attribute__((aligned(64)));
static uint8_t dst[4096] __attribute__((aligned(64)));
static int32_t idx32[8] = {5, 0, 3, 3, 7};
static npu_desc_t descs[8] __attribute__((aligned(64)));
static volatile uint64_t flag __attribute__((aligned(64)));

int main(void) {
  enable_rocc();
  for (int i = 0; i < 4096; i++) src[i] = (uint8_t)(i * 7 + 3);

  npu_setr(3, 0x1234567890abcdefull);
  CHECK(npu_getr(3) == 0x1234567890abcdefull, "getr %lx", (unsigned long)npu_getr(3));

  // COPY2D: 5 rows of 100 bytes, unaligned src/dst, strides 150 / 130
  memset(dst, 0, sizeof(dst));
  npu_d_copy2d(&descs[0], 5, 100, src + 3, dst + 17, 150, 130);
  uint64_t t0 = rdcycle();
  npu_exec(descs, 1);
  uint64_t st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  CHECK(st == 0, "fence status %lx", (unsigned long)st);
  for (int r = 0; r < 5; r++) CHECK(memcmp(dst + 17 + r * 130, src + 3 + r * 150, 100) == 0, "copy row %d", r);
  CHECK(dst[16] == 0 && dst[17 + 100] == 0, "copy overwrote neighbours");
  printf("copy2d: %lu cycles\n", (unsigned long)(t1 - t0));

  // GATHER with int32 indices: rows of 72 bytes from a table with stride 80
  memset(dst, 0, sizeof(dst));
  npu_d_gather(&descs[0], 5, 72, src + 1, idx32, NPU_DT_I32, dst + 5, 80, 72);
  npu_exec(descs, 1);
  CHECK(npu_fence() == 0, "gather status");
  for (int r = 0; r < 5; r++) CHECK(memcmp(dst + 5 + r * 72, src + 1 + idx32[r] * 80, 72) == 0, "gather row %d", r);

  // command buffer: SETR p7 = dst+1000, COPY2D with dst indirect through p7, STORER p7 -> flag
  memset(dst, 0, sizeof(dst));
  flag = 0;
  npu_d_reg(&descs[0], NPU_OP_SETR, 7, (uint64_t)(uintptr_t)(dst + 1000));
  npu_d_copy2d(&descs[1], 1, 333, src + 64, 0, 0, 0);
  npu_d_indirect(&descs[1], 10, 7);
  npu_d_reg(&descs[2], NPU_OP_ADDR, 7, 5);
  npu_d_reg(&descs[3], NPU_OP_STORER, 7, (uint64_t)(uintptr_t)&flag);
  npu_exec(descs, 4);
  CHECK(npu_fence() == 0, "cmdbuf status");
  CHECK(memcmp(dst + 1000, src + 64, 333) == 0, "indirect copy");
  CHECK(flag == (uint64_t)(uintptr_t)(dst + 1005), "storer flag %lx", (unsigned long)flag);

  // big aligned copy for bandwidth
  npu_d_copy2d(&descs[0], 1, 4096, src, dst, 0, 0);
  t0 = rdcycle();
  npu_exec(descs, 1);
  npu_fence_sync();
  t1 = rdcycle();
  CHECK(memcmp(dst, src, 4096) == 0, "4K copy");
  printf("copy 4KB: %lu cycles (%lu B/cycle x100)\n", (unsigned long)(t1 - t0), (unsigned long)(409600 / (t1 - t0)));
  printf("perf: busy=%lu rd=%lu wr=%lu descs=%lu\n", (unsigned long)npu_perf(NPU_PERF_CYCLES_BUSY),
         (unsigned long)npu_perf(NPU_PERF_BYTES_RD), (unsigned long)npu_perf(NPU_PERF_BYTES_WR),
         (unsigned long)npu_perf(NPU_PERF_DESCS));
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
