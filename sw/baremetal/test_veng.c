// VEC descriptors side by side on the VXU engines (NPU_VF_ASYNC): one VEC DIV over 16 rows (compute-bound: ~14 uops per
// element), split, against the whole descriptor's result; a copy after async parts sees all their writes; a fence waits
// for async parts with nothing after them.  The checks sample every 7th element (the CPU's loops set a simulation's
// length; npu-llm's token identity covers all the data).
#include "common.h"
#include "npu_ucode_lib.h"
#define R 16
#define C 320
static float x[R * C] __attribute__((aligned(64))), b[C] __attribute__((aligned(64)));
static float y[R * C] __attribute__((aligned(64))), z[R * C] __attribute__((aligned(64))), gold[R * C];
static uint64_t prog[NPU_UPROG_MAX] __attribute__((aligned(64)));
static npu_desc_t d[16] __attribute__((aligned(64)));

static int check(const float *o) {
  int bad = 0;
  for (int i = 0; i < R * C; i += 7) if (o[i] != gold[i]) bad++;
  return bad;
}

// bounded wait: a stuck NPU fails the test here instead of hanging it
static uint64_t finish(void) {
  for (int i = 0; i < 100000; i++) {
    uint64_t s = npu_status();
    asm volatile("addi %0, %0, 0" : "+r"(s));
    if (!((s >> 32) & 1) && !(s & 0xffffffffu)) return npu_fence_sync();
  }
  printf("NPU stuck: status=%lx perf descs=%lu\n", (unsigned long)npu_status(), (unsigned long)npu_perf(NPU_PERF_DESCS));
  g_fail++;
  return ~0ul;
}

static void clear(float *o) {
  memset(o, 0, sizeof(y));
  asm volatile("fence");
}

// n VEC descriptors over the rows; async: all but the last when last_sync, else all
static int parts(int n, int last_sync) {
  const int per = (R + n - 1) / n;
  for (int i = 0; i < n; i++) {
    npu_vec_args_t v = {0};
    v.fn = NPU_V_DIV; v.rows = per < R - i * per ? per : R - i * per;
    v.cols = C; v.src0 = x + i * per * C; v.src1 = b; v.dst = y + i * per * C; v.prog = prog;
    v.rs0 = C * 4; v.rsD = C * 4; v.cs0 = 1; v.cs1 = 1; v.csD = 1; v.imm0 = 1.f; v.dt1 = NPU_DT_F32; v.dt2 = NPU_DT_F32;
    npu_d_vec(&d[i], &v);
    if (i + 1 < n || !last_sync) d[i].s[0] |= NPU_VF_ASYNC << 8;
  }
  return n;
}

static uint64_t run(int n, const char *what) {
  // twice: the second pass finds the lines in the L2, not dirty in the hart's cache (else probes set the pace)
  npu_exec(d, n);
  uint64_t st = finish();
  uint64_t t0 = rdcycle();
  npu_exec(d, n);
  st |= finish();
  uint64_t t = rdcycle() - t0;
  int bad = check(y);
  printf("%s: %s status=%lu cycles=%lu\n", what, bad ? "FAIL" : "ok", (unsigned long)st, (unsigned long)t);
  CHECK(bad == 0 && st == 0, "%s", what);
  return t;
}

int main(void) {
  enable_rocc();
  const unsigned E = npu_caps_vengines(npu_perf(NPU_PERF_CAPS));
  printf("VXU engines: %u\n", E);
  for (unsigned i = 0; i < NPU_UPROG_TABLE_LEN; i++)
    if (npu_uprog_table[i].fn == NPU_V_DIV) memcpy(prog, npu_uprog_table[i].prog, npu_uprog_table[i].len * 8);
  for (int i = 0; i < R * C; i++) x[i] = (float)(i % 17) * 0.25f - 1.f;
  for (int i = 0; i < C; i++) b[i] = (float)(i % 5) + 1.f;
  asm volatile("fence");
  // a cold run for the programs (each engine fetches once), then the timed ones
  clear(y);
  npu_exec(d, parts(1, 1));
  CHECK(finish() == 0, "whole");
  for (int i = 0; i < R * C; i += 7) gold[i] = y[i];
  CHECK(gold[7] == x[7] / b[7], "div %d", (int)(gold[7] * 1000));
  uint64_t t1 = run(parts(1, 1), "one descriptor");
  clear(y); uint64_t tE = run(parts(E, 1), "E parts");
  printf("speed-up x100: %lu\n", (unsigned long)(t1 * 100 / tE));
  CHECK(E == 1 || t1 * 100 / tE > 100 + 50 * (E - 1), "engines overlap");
  // more parts than engines: the next one waits for a free engine
  clear(y); run(parts(8, 1), "8 parts");
  // all async: the fence alone must wait for them
  clear(y); run(parts(E + 1, 0), "all async, then fence");
  // a copy right after async parts reads what they wrote
  clear(y); clear(z);
  int n = parts(E + 1, 0);
  npu_d_copy2d(&d[n], R, C * 4, y, z, C * 4, C * 4);
  npu_exec(d, n + 1);
  uint64_t st = finish();
  int bad = check(z);
  printf("async then copy: %s status=%lu\n", bad ? "FAIL" : "ok", (unsigned long)st);
  CHECK(bad == 0 && st == 0, "copy after async");
  // P-register moves overlap async parts: the indirect base of the second part is set between them
  clear(y);
  n = parts(2, 1);
  static npu_desc_t q[3] __attribute__((aligned(64)));
  q[0] = d[0];
  npu_d_reg(&q[1], NPU_OP_SETR, 9, (uint64_t)(uintptr_t)(y + R / 2 * C));
  q[2] = d[1];
  npu_d_indirect(&q[2], 10, 9);
  npu_exec(q, 3);
  st = finish();
  bad = check(y);
  printf("SETR between parts: %s status=%lu\n", bad ? "FAIL" : "ok", (unsigned long)st);
  CHECK(bad == 0 && st == 0, "setr between parts");
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
