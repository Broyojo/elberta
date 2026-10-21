// An interrupt arrives while an npu.fence is in flight, and the trap handler stores the fence's destination
// register (as OpenSBI's trap entry stores every register). The store must wait for the NPU response and then
// complete: the core and the NPU must not deadlock, and the GEMM result must still be exact.
#include "common.h"
#include "vectors_gemm.h"
#define MSIP0 (*(volatile uint32_t *)0x02000000ul)

static npu_desc_t d __attribute__((aligned(64)));
static volatile uint64_t area[4];  // [0] s3 seen by the handler, [1] t1 save, [2] interrupts taken

// minimal handler: swap t0 with mscratch (= &area), store s3 (still pending on the NPU), clear MSIP, return
__attribute__((naked, aligned(4))) static void handler(void) {
  asm volatile(
      "csrrw t0, mscratch, t0\n"
      "sd t1, 8(t0)\n"
      "sd s3, 0(t0)\n"
      "li t1, 0x02000000\n"
      "sw zero, 0(t1)\n"
      "ld t1, 16(t0)\n"
      "addi t1, t1, 1\n"
      "sd t1, 16(t0)\n"
      "ld t1, 8(t0)\n"
      "csrrw t0, mscratch, t0\n"
      "mret\n");
}

static void run(const char *name, int M, int N, int K, const int8_t *a, const uint8_t *b, const uint16_t *sa,
                const uint16_t *sb, float *c, const float *exp) {
  npu_gemm_args_t g = {0};
  g.M = M; g.N = N; g.K = K; g.A = a; g.B = b; g.SA = sa; g.SB = sb; g.C = c;
  g.dtA = NPU_DT_I8; g.dtB = NPU_DT_I4; g.dtC = NPU_DT_F32; g.dtS = NPU_DT_F16;
  g.lda = K; g.ldb = K / 2; g.ldc = N * 4; g.ldsa = K / 32 * 2; g.ldsb = K / 32 * 2; g.alpha = 1.f;
  npu_d_gemm(&d, &g);
  memset(c, 0, M * N * 4);
  uint64_t before = area[2], st;
  uint64_t t0 = rdcycle();
  asm volatile(
      "mv a0, %[d]\n"
      "li a1, 1\n"
      ".insn r CUSTOM_0, 3, 0, x0, a0, a1\n"  // npu.exec
      ".insn r CUSTOM_0, 4, 3, s3, x0, x0\n"  // npu.fence -> s3 (response pending while the GEMM runs)
      "li t2, 0x02000000\n"
      "li t3, 1\n"
      "sw t3, 0(t2)\n"                         // raise MSIP: the interrupt is taken with s3 still pending
      "mv %[st], s3\n"
      : [st] "=r"(st)
      : [d] "r"(&d)
      : "a0", "a1", "s3", "t2", "t3", "memory");
  uint64_t t1 = rdcycle();
  int bad = 0;
  for (int i = 0; i < M * N; i++) {
    uint32_t x, y;
    memcpy(&x, &c[i], 4); memcpy(&y, &exp[i], 4);
    if (x != y) bad++;
  }
  printf("%s: %s status=%lu irq_taken=%lu handler_saw_s3=%lu cycles=%lu\n", name, bad ? "FAIL" : "ok",
         (unsigned long)st, (unsigned long)(area[2] - before), (unsigned long)area[0], (unsigned long)(t1 - t0));
  CHECK(bad == 0 && st == 0 && area[2] == before + 1 && area[0] == st, "%s", name);
}

int main(void) {
  enable_rocc();
  asm volatile("csrw mscratch, %0" ::"r"((uint64_t)area));
  asm volatile("csrw mtvec, %0" ::"r"((uint64_t)handler));
  asm volatile("csrs mie, %0" ::"r"(1ul << 3));
  asm volatile("csrs mstatus, %0" ::"r"(1ul << 3));
  run("gemv+irq", GEMV_M, GEMV_N, GEMV_K, gemv_a, gemv_b, gemv_sa, gemv_sb, gemv_c, gemv_exp);
  run("gemm+irq", GEMM_M, GEMM_N, GEMM_K, gemm_a, gemm_b, gemm_sa, gemm_sb, gemm_c, gemm_exp);
  asm volatile("csrc mstatus, %0" ::"r"(1ul << 3));
  printf(g_fail ? "TEST FAILED (%d)\n" : "TEST PASSED\n", g_fail);
  return g_fail;
}
