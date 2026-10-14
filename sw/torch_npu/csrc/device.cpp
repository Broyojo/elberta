// Device plumbing for the "npu" (PrivateUse1) backend: allocator, device
// guard, hooks, tensor factories, views, resize/set_, copies and fills.
#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/resize_native.h>
#include <ATen/ops/set_native.h>
#include <ATen/ops/unfold_native.h>
#include <ATen/ops/view_native.h>
#include <ATen/CPUGeneratorImpl.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>

#include <cstring>

#include "common.h"

namespace tnpu {

// ---------------------------------------------------------------- dtypes --
int npu_dt(at::ScalarType t) {
  switch (t) {
  case at::kFloat: return NPU_DT_F32;
  case at::kBFloat16: return NPU_DT_BF16;
  case at::kHalf: return NPU_DT_F16;
  case at::kChar: return NPU_DT_I8;
  case at::kByte: return NPU_DT_U8;
  case at::kBool: return NPU_DT_U8;
  case at::kInt: return NPU_DT_I32;
  case at::kLong: return NPU_DT_I64;
  default: return NPU_DT_NONE;
  }
}

npuk::TV to_tv(const at::Tensor &t) {
  npuk::TV v;
  TORCH_CHECK(t.dim() <= npuk::MAXD, "npu: too many dims");
  v.p = t.numel() ? const_cast<void *>(t.const_data_ptr()) : nullptr;
  v.dt = npu_dt(t.scalar_type());
  v.es = (int)t.element_size();
  v.nd = (int)t.dim();
  for (int i = 0; i < v.nd; i++) {
    v.sz[i] = t.size(i);
    v.st[i] = t.stride(i);
  }
  return v;
}

npuk::TV to_tv_bcast(const at::Tensor &t, at::IntArrayRef shape) {
  npuk::TV v = to_tv(t);
  int nd = (int)shape.size(), off = nd - (int)t.dim();
  TORCH_CHECK(off >= 0 && nd <= npuk::MAXD, "npu: bad broadcast");
  npuk::TV r = v;
  r.nd = nd;
  for (int i = 0; i < nd; i++) {
    r.sz[i] = shape[i];
    int j = i - off;
    if (j < 0 || t.size(j) == 1) r.st[i] = 0;
    else r.st[i] = t.stride(j);
  }
  return r;
}

// ------------------------------------------------------------- allocator --
namespace {
void npu_free(void *p) { npurt::free64(p); }

struct NpuAllocator final : c10::Allocator {
  c10::DataPtr allocate(size_t n) override {
    void *p = n ? npurt::alloc64(n) : nullptr;
    return {p, p, &npu_free, npu_device()};
  }
  c10::DeleterFnPtr raw_deleter() const override { return &npu_free; }
  void copy_data(void *dest, const void *src, std::size_t count) const override { memcpy(dest, src, count); }
};
NpuAllocator g_alloc;
}  // namespace

c10::Allocator *npu_allocator() { return &g_alloc; }

c10::Storage wrap_cpu_storage_as_npu(const c10::Storage &cpu) {
  auto *keep = new c10::Storage(cpu);
  void *data = const_cast<void *>(cpu.data());
  c10::DataPtr dp(data, keep, [](void *ctx) { delete static_cast<c10::Storage *>(ctx); }, npu_device());
  return c10::Storage(c10::Storage::use_byte_size_t(), cpu.nbytes(), std::move(dp), &g_alloc, /*resizable=*/true);
}

// ---------------------------------------------------------- device guard --
namespace {
struct NpuGuardImpl final : c10::impl::DeviceGuardImplInterface {
  c10::DeviceType type() const override { return kNPU; }
  c10::Device exchangeDevice(c10::Device) const override { return npu_device(); }
  c10::Device getDevice() const override { return npu_device(); }
  void setDevice(c10::Device d) const override {
    TORCH_CHECK(d.type() == kNPU && (d.index() == 0 || d.index() == -1), "npu: only device npu:0 exists");
  }
  void uncheckedSetDevice(c10::Device) const noexcept override {}
  c10::Stream getStream(c10::Device d) const noexcept override { return c10::Stream(c10::Stream::DEFAULT, npu_device()); }
  c10::Stream getDefaultStream(c10::Device) const override { return c10::Stream(c10::Stream::DEFAULT, npu_device()); }
  c10::Stream getStreamFromGlobalPool(c10::Device, bool = false) const override {
    return c10::Stream(c10::Stream::DEFAULT, npu_device());
  }
  c10::Stream getNewStream(c10::Device, int = 0) const override { return c10::Stream(c10::Stream::DEFAULT, npu_device()); }
  c10::Stream exchangeStream(c10::Stream) const noexcept override { return c10::Stream(c10::Stream::DEFAULT, npu_device()); }
  c10::DeviceIndex deviceCount() const noexcept override { return 1; }
  // Every kernel ends with npu.fence, so streams/events are always complete.
  void destroyEvent(void *, const c10::DeviceIndex) const noexcept override {}
  void record(void **, const c10::Stream &, const c10::DeviceIndex, const c10::EventFlag) const override {}
  void block(void *, const c10::Stream &) const override {}
  bool queryEvent(void *) const override { return true; }
  bool queryStream(const c10::Stream &) const override { return true; }
  void synchronizeStream(const c10::Stream &) const override {}
  void synchronizeEvent(void *) const override {}
  void synchronizeDevice(const c10::DeviceIndex) const override {}
  double elapsedTime(void *, void *, const c10::DeviceIndex) const override { return 0.0; }
};
C10_REGISTER_GUARD_IMPL(PrivateUse1, NpuGuardImpl);

// ----------------------------------------------------------------- hooks --
struct NpuHooks final : at::PrivateUse1HooksInterface {
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return true; }
  const at::Generator &getDefaultGenerator(c10::DeviceIndex) const override {
    // Random ops run in the CPU fallback with the CPU generator.
    return at::detail::getDefaultCPUGenerator();
  }
  at::Generator getNewGenerator(c10::DeviceIndex) const override { return at::detail::createCPUGenerator(); }
  at::Device getDeviceFromPtr(void *) const override { return npu_device(); }
  bool isPinnedPtr(const void *) const override { return false; }
  c10::Allocator *getPinnedMemoryAllocator() const override { return c10::GetCPUAllocator(); }
  bool hasPrimaryContext(c10::DeviceIndex) const override { return true; }
  c10::DeviceIndex deviceCount() const override { return 1; }
  void setCurrentDevice(c10::DeviceIndex) const override {}
  c10::DeviceIndex getCurrentDevice() const override { return 0; }
  c10::DeviceIndex exchangeDevice(c10::DeviceIndex) const override { return 0; }
  c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex) const override { return 0; }
  void resizePrivateUse1Bytes(const c10::Storage &storage, size_t newsize) const override {
    at::native::resize_bytes_cpu(storage.unsafeGetStorageImpl(), newsize);
  }
};

struct Registrar {
  Registrar() {
    c10::SetAllocator(kNPU, &g_alloc);
    at::RegisterPrivateUse1HooksInterface(new NpuHooks());
  }
} g_registrar;

// ------------------------------------------------------ factory / views --
at::Tensor empty_memory_format(at::IntArrayRef size, std::optional<at::ScalarType> dtype, std::optional<at::Layout> layout,
                               std::optional<at::Device> device, std::optional<bool> pin_memory,
                               std::optional<at::MemoryFormat> memory_format) {
  count_native_call("aten::empty.memory_format");
  TORCH_CHECK(!layout || *layout == at::kStrided, "npu: only strided tensors are supported");
  return at::detail::empty_generic(size, &g_alloc, c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                                   c10::dtype_or_default(dtype), memory_format);
}

at::Tensor empty_strided(at::IntArrayRef size, at::IntArrayRef stride, std::optional<at::ScalarType> dtype,
                         std::optional<at::Layout> layout, std::optional<at::Device> device, std::optional<bool> pin_memory) {
  count_native_call("aten::empty_strided");
  TORCH_CHECK(!layout || *layout == at::kStrided, "npu: only strided tensors are supported");
  return at::detail::empty_strided_generic(size, stride, &g_alloc, c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                                           c10::dtype_or_default(dtype));
}

at::Tensor &set_empty(at::Tensor &self) {
  c10::Storage storage(c10::Storage::use_byte_size_t(), 0, &g_alloc, true);
  return at::native::set_storage_cpu_(self, storage, 0, {0}, {});
}

const at::Tensor &resize_(const at::Tensor &self, at::IntArrayRef size, std::optional<at::MemoryFormat> memory_format) {
  return at::native::resize_(self, size, memory_format);
}

// ---------------------------------------------------------------- copies --
bool copy_native(const at::Tensor &self, const at::Tensor &src) {
  if (!native_enabled("aten::copy_")) return false;
  if (!is_host_mem(self) || !is_host_mem(src)) return false;
  if (self.is_conj() != src.is_conj() || self.is_neg() != src.is_neg()) return false;
  if (self.is_complex() != src.is_complex()) return false;
  if (self.numel() == 0) return true;
  // dtype conversions through the VXU only where exact w.r.t. PyTorch's casts
  if (self.scalar_type() != src.scalar_type()) {
    if (self.scalar_type() == at::kBool) return false;  // needs x != 0 semantics
    int sd = npu_dt(src.scalar_type()), dd = npu_dt(self.scalar_type());
    if (sd == NPU_DT_NONE || dd == NPU_DT_NONE) return false;
    bool ok = npuk::is_float_dt(dd) ||                                                  // anything -> float: same rounding as PyTorch
              ((dd == NPU_DT_I32 || dd == NPU_DT_I64) && (sd == NPU_DT_I8 || sd == NPU_DT_U8));  // exact widening
    if (!ok) return false;
  }
  // overlapping source and destination (other than identical views)
  if (self.storage().is_alias_of(src.storage()) || self.storage().data() == src.storage().data()) {
    if (self.data_ptr() == src.data_ptr() && self.sizes().equals(src.sizes()) && self.strides().equals(src.strides()) &&
        self.scalar_type() == src.scalar_type())
      return true;
    return false;
  }
  if (!at::is_expandable_to(src.sizes(), self.sizes())) return false;
  npuk::TV d = to_tv(self), s = to_tv_bcast(src, self.sizes());
  if (src.scalar_type() == at::kBool && self.scalar_type() != at::kBool) s.dt = NPU_DT_U8;
  npurt::Cmd c;
  if (!npuk::copy(c, d, s)) return false;
  run("aten::copy_", c);
  return true;
}

at::Tensor &copy_(at::Tensor &self, const at::Tensor &src, bool non_blocking) {
  if (copy_native(self, src)) return self;
  return NPU_FALLBACK(copy_, self, src, non_blocking);
}

at::Tensor _copy_from(const at::Tensor &self, const at::Tensor &dst, bool non_blocking) {
  at::Tensor d = dst;
  copy_(d, self, non_blocking);
  return dst;
}

at::Tensor _copy_from_and_resize(const at::Tensor &self, const at::Tensor &dst) {
  at::native::resize_(dst, self.sizes(), std::nullopt);
  at::Tensor d = dst;
  copy_(d, self, false);
  return dst;
}

// ------------------------------------------------------------------ fill --
bool fill_native(const at::Tensor &self, const at::Scalar &value) {
  if (!native_enabled("aten::fill_")) return false;
  if (self.is_complex() || self.is_conj() || self.is_neg() || self.is_quantized()) return false;
  if (self.numel() == 0) return true;
  if (self.scalar_type() == at::kDouble || npu_dt(self.scalar_type()) != NPU_DT_NONE || self.element_size() <= 8) {
    // value converted to self's dtype with PyTorch's own conversion
    at::Tensor v = at::scalar_tensor(value, at::TensorOptions().dtype(self.scalar_type()));
    npuk::TV d = to_tv(self);
    npurt::Cmd c;
    if (!npuk::fill(c, d, v.const_data_ptr())) return false;
    run("aten::fill_", c);
    return true;
  }
  return false;
}

at::Tensor &fill_scalar(at::Tensor &self, const at::Scalar &value) {
  if (fill_native(self, value)) return self;
  return NPU_FALLBACK(fill__Scalar, self, value);
}

at::Tensor &fill_tensor(at::Tensor &self, const at::Tensor &value) {
  if (value.dim() == 0 && !value.is_complex()) {
    at::Scalar s = value.item();
    if (fill_native(self, s)) return self;
  }
  return NPU_FALLBACK(fill__Tensor, self, value);
}

at::Tensor &zero_(at::Tensor &self) {
  if (fill_native(self, 0)) return self;
  return NPU_FALLBACK(zero_, self);
}

at::Tensor view_counted(const at::Tensor &self, at::IntArrayRef size) { return at::native::view(self, size); }

}  // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(empty_memory_format));
  m.impl("empty_strided", TORCH_FN(empty_strided));
  m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
  m.impl("view", TORCH_FN(view_counted));
  m.impl("_reshape_alias", TORCH_FN(at::native::_reshape_alias));
  m.impl("unfold", TORCH_FN(at::native::unfold));
  m.impl("resize_", TORCH_FN(resize_));
  m.impl("set_.source_Storage", TORCH_FN(at::native::set_));
  m.impl("set_.source_Storage_storage_offset", TORCH_FN(at::native::set_storage_cpu_));
  m.impl("set_.source_Tensor", TORCH_FN(at::native::set_tensor_));
  m.impl("set_", TORCH_FN(set_empty));
  m.impl("copy_", TORCH_FN(copy_));
  m.impl("_copy_from", TORCH_FN(_copy_from));
  m.impl("_copy_from_and_resize", TORCH_FN(_copy_from_and_resize));
  m.impl("fill_.Scalar", TORCH_FN(fill_scalar));
  m.impl("fill_.Tensor", TORCH_FN(fill_tensor));
  m.impl("zero_", TORCH_FN(zero_));
}

}  // namespace tnpu
