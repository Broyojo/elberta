// torch_npu: PyTorch PrivateUse1 backend ("npu") for the edge-LLM SoC NPU.
#pragma once
#include <ATen/ATen.h>
#include <ATen/Operators.h>
#include <ATen/native/CPUFallback.h>
#include <c10/core/CPUAllocator.h>
#include <torch/library.h>

#include <string>

#include "npu_kernels.h"
#include "npu_runtime.h"

namespace tnpu {

constexpr c10::DeviceType kNPU = c10::DeviceType::PrivateUse1;
inline c10::Device npu_device() { return c10::Device(kNPU, 0); }

// ATen dtype -> npu_dtype (NPU_DT_NONE for types only movable as bytes, -1 if unsupported)
int npu_dt(at::ScalarType t);
inline bool is_npu(const at::Tensor &t) { return t.defined() && t.device().type() == kNPU; }
// A host tensor is any tensor whose memory the NPU can address (all of them in
// the unified-memory SoC): npu tensors and CPU tensors.
inline bool is_host_mem(const at::Tensor &t) {
  return t.defined() && (t.device().type() == kNPU || t.device().type() == c10::DeviceType::CPU) && t.layout() == at::kStrided &&
         !t.is_quantized();
}
// strided view of a tensor for the kernel library
npuk::TV to_tv(const at::Tensor &t);
// view broadcast to `shape` (stride 0 on broadcast dims)
npuk::TV to_tv_bcast(const at::Tensor &t, at::IntArrayRef shape);

// Native-kernel control and accounting
bool native_enabled(const char *op);
void run(const char *op, npurt::Cmd &c);  // submit + per-op stats (descriptors, bytes, MACs)
void count_native_call(const char *op);   // op handled natively without NPU work (views, metadata)

// zero-copy boxed CPU fallback
void npu_fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack);

// Allocator for npu tensors (64-byte aligned host memory)
c10::Allocator *npu_allocator();
// Wrap memory owned by a CPU storage as an npu storage (zero copy)
c10::Storage wrap_cpu_storage_as_npu(const c10::Storage &cpu);

}  // namespace tnpu

#define NPU_FALLBACK(OPNAME, ...) \
  at::native::call_fallback_fn<&tnpu::npu_fallback, ATEN_OP(OPNAME)>::call(__VA_ARGS__)
#define NPU_FALLBACK_SYMINT(OPNAME, ...) \
  at::native::call_fallback_fn_symint<&tnpu::npu_fallback, ATEN_OP(OPNAME)>::call(__VA_ARGS__)
