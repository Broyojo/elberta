/* Host-emulation extras (only exist when the npu_rocc.h instructions are
 * provided by the functional model, i.e. on non-RISC-V hosts). */
#ifndef NPU_HOST_H
#define NPU_HOST_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  uint32_t opcode, fn, flags, x;
  uint64_t M, N, K, batch;
  uint64_t bytes_rd, bytes_wr, macs, fmacs, vec_elems;
} npu_host_desc_rec_t;

typedef void (*npu_host_trace_fn)(const npu_host_desc_rec_t *rec, void *ctx);

#if !defined(__riscv)
void npu_host_set_threads(int n);
void npu_host_set_tile(unsigned t); /* NPU tile used by the calling thread's instructions (default 0) */
void npu_host_set_trace(npu_host_trace_fn fn, void *ctx);
int npu_host_is_emulated(void);
#else
static inline void npu_host_set_threads(int n) { (void)n; }
static inline void npu_host_set_tile(unsigned t) { (void)t; }
static inline void npu_host_set_trace(npu_host_trace_fn fn, void *ctx) { (void)fn; (void)ctx; }
static inline int npu_host_is_emulated(void) { return 0; }
#endif

#ifdef __cplusplus
}
#endif
#endif
