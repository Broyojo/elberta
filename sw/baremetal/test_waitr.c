// LOADR and WAITR on one hart: the NPU waits on a word that the CPU writes while the command buffer runs.
//   1. LOADR P3 <- word, STORER P3 -> out (round trip of a memory word through a P-register)
//   2. WAITR P2 on `go` (re-read every 16 cycles), then COPY2D: the copy must not happen before the CPU
//      sets go; the NPU stays busy (STATUS) until then
//   3. WAITR with a read budget on a word that never arrives: error bit NPU_ERR_WAIT_TIMEOUT, later
//      descriptors still run
#include "common.h"

static volatile uint64_t word[8] __attribute__((aligned(64))) = {0x1234567890abcdefull};
static volatile uint64_t out[8] __attribute__((aligned(64)));
static volatile uint64_t go[8] __attribute__((aligned(64)));
static uint8_t src[256] __attribute__((aligned(64))), dst[256] __attribute__((aligned(64)));
static npu_desc_t d[8] __attribute__((aligned(64)));

int main(void) {
  enable_rocc();
  for (int i = 0; i < 256; i++) src[i] = (uint8_t)(i * 7 + 1);
  npu_d_reg(&d[0], NPU_OP_LOADR, 3, (uint64_t)(uintptr_t)word);
  npu_d_reg(&d[1], NPU_OP_STORER, 3, (uint64_t)(uintptr_t)out);
  npu_exec(d, 2);
  uint64_t st = npu_fence_sync();
  CHECK(st == 0 && out[0] == 0x1234567890abcdefull, "LOADR/STORER: status %lu out %lx", (unsigned long)st, (unsigned long)out[0]);

  npu_d_reg(&d[0], NPU_OP_SETR, 2, 5);
  npu_d_waitr(&d[1], 2, go, 16, 0);
  npu_d_copy2d(&d[2], 1, 256, src, dst, 256, 256);
  uint64_t t0 = rdcycle();
  npu_exec(d, 3);
  for (volatile int i = 0; i < 2000; i++);  // the NPU polls meanwhile
  int early = 0;
  for (int i = 0; i < 256; i++) early += dst[i] != 0;
  uint64_t busy = (npu_status() >> 32) & 1;
  go[0] = 4;                                // not yet: 4 < 5
  for (volatile int i = 0; i < 500; i++);
  for (int i = 0; i < 256; i++) early += dst[i] != 0;
  go[0] = 5;
  st = npu_fence_sync();
  uint64_t t1 = rdcycle();
  int bad = 0;
  for (int i = 0; i < 256; i++) bad += dst[i] != src[i];
  CHECK(early == 0 && busy == 1, "copy ran before the wait was released (%d bytes, busy %lu)", early, (unsigned long)busy);
  CHECK(st == 0 && bad == 0, "after release: status %lu, %d bad bytes", (unsigned long)st, bad);

  npu_d_reg(&d[0], NPU_OP_SETR, 2, 100);
  npu_d_waitr(&d[1], 2, go, 8, 4);
  npu_d_reg(&d[2], NPU_OP_SETR, 4, 77);
  npu_d_reg(&d[3], NPU_OP_STORER, 4, (uint64_t)(uintptr_t)out);
  uint64_t t2 = rdcycle();
  npu_exec(d, 4);
  st = npu_fence_sync();
  uint64_t t3 = rdcycle();
  CHECK(st == NPU_ERR_WAIT_TIMEOUT && out[0] == 77, "timeout: status %lu out %lu", (unsigned long)st, (unsigned long)out[0]);
  printf("wait released by the CPU after %lu cycles; 4-read timeout after %lu cycles\n", (unsigned long)(t1 - t0),
         (unsigned long)(t3 - t2));
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail != 0;
}
