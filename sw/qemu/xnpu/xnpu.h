/*
 * libxnpu: the Xnpu NPU (npu/include/npu_isa.h) as a device model for QEMU
 * linux-user.  QEMU's riscv64 translator decodes custom-0 and calls
 * xnpu_insn() from a TCG helper; descriptors and operands are read and written
 * directly in guest memory through the translation callback (linux-user maps
 * the guest address space linearly, so a guest VA range maps to one host
 * pointer once it has been checked against QEMU's page flags).
 *
 * One NPU per emulated process (P registers, perf counters, error status).
 */
#ifndef XNPU_H
#define XNPU_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Return a host pointer for guest [va, va+len) if mapped readable (and
 * writable if write != 0), else NULL. */
typedef void *(*xnpu_xlate_fn)(uint64_t va, uint64_t len, int write);

/* Idempotent. */
void xnpu_init(xnpu_xlate_fn xlate);

/* Execute one Xnpu instruction: funct7 (enum npu_funct), the values of rs1 and
 * rs2 (0 when the instruction's xs1/xs2 bit is clear).  Returns the value
 * written to rd (ignored when xd is clear). */
uint64_t xnpu_insn(unsigned funct7, uint64_t rs1, uint64_t rs2);

/* Called by QEMU before the emulated process exits: prints the instruction /
 * descriptor statistics if XNPU_STATS is set.  Idempotent. */
void xnpu_exit(void);

/* Error bit reported by npu.fence when a descriptor touched an unmapped (or
 * read-only, for writes) guest address.  QEMU-specific: the functional model
 * itself has no MMU; such accesses read zeros and drop writes. */
#define XNPU_ERR_FAULT 0x8000u

#ifdef __cplusplus
}
#endif
#endif
