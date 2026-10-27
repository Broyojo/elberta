// Zero-copy boxed CPU fallback and per-op accounting.
//
// Every op without a native NPU kernel lands here.  Because CPU and NPU share
// one coherent virtual address space, an npu tensor's memory *is* CPU memory:
// we re-wrap each npu tensor argument as a CPU tensor aliasing the same bytes
// (one alias storage per npu storage, so CPU-side aliasing/overlap checks see
// the true sharing), run the CPU kernel, and re-wrap CPU results as npu
// tensors without copying:
//   * results that live in an alias storage (views of inputs) get the original
//     npu storage back, preserving view semantics;
//   * freshly allocated CPU results are adopted as npu storage (the npu
//     storage's DataPtr keeps the CPU storage alive);
//   * mutable (in-place / out=) arguments are returned as the original npu
//     tensor objects; if the CPU kernel resized them (storage reallocation)
//     the npu storage adopts the new memory and the metadata is synced.
// Sparse COO and compressed (CSR/CSC/BSR/BSC) tensors are containers of strided tensors: they cross the
// boundary by rebuilding the container around the aliased index/value tensors (no data copies), and the
// sparse npu dispatch keys use the same fallback.
#include <ATen/SparseCsrTensorImpl.h>
#include <ATen/SparseTensorImpl.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <chrono>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "common.h"
#include "npu_host.h"
#include "stats.h"

namespace tnpu {

// ----------------------------------------------------------------- stats --
namespace {
std::mutex g_mu;
std::map<std::string, OpStat> g_native;
std::map<std::string, uint64_t> g_fallback;
bool g_native_on = true;
std::unordered_set<std::string> g_disabled;
// trace
bool g_tracing = false;
std::vector<TraceRec> g_trace;
thread_local const char *t_cur_op = "";

void trace_cb(const npu_host_desc_rec_t *r, void *) {
  TraceRec t;
  t.op = t_cur_op;
  t.rec = *r;
  g_trace.push_back(t);
}
}  // namespace

bool native_enabled(const char *op) {
  if (!g_native_on) return false;
  if (g_disabled.empty()) return true;
  std::lock_guard<std::mutex> g(g_mu);
  return !g_disabled.count(op);
}

void set_native_enabled(bool on) { g_native_on = on; }
void set_op_disabled(const std::string &op, bool disabled) {
  std::lock_guard<std::mutex> g(g_mu);
  if (disabled) g_disabled.insert(op);
  else g_disabled.erase(op);
}

void run(const char *op, npurt::Cmd &c) {
  npurt::Perf p0 = npurt::perf_read();
  const char *prev = t_cur_op;
  t_cur_op = op;
  try {
    c.submit();
  } catch (const npurt::Error &e) {
    t_cur_op = prev;
    TORCH_CHECK(false, op, ": ", e.what());
  }
  t_cur_op = prev;
  npurt::Perf d = npurt::perf_read() - p0;
  std::lock_guard<std::mutex> g(g_mu);
  OpStat &s = g_native[op];
  s.calls++;
  s.descs += d.v[NPU_PERF_DESCS];
  s.bytes_rd += d.v[NPU_PERF_BYTES_RD];
  s.bytes_wr += d.v[NPU_PERF_BYTES_WR];
  s.macs += d.v[NPU_PERF_MACS];
  s.fmacs += d.v[NPU_PERF_FMACS];
  s.vec_elems += d.v[NPU_PERF_VEC_ELEMS];
}

void count_native_call(const char *op) {
  std::lock_guard<std::mutex> g(g_mu);
  g_native[op].calls++;
}

std::map<std::string, OpStat> get_native_stats() {
  std::lock_guard<std::mutex> g(g_mu);
  return g_native;
}
std::map<std::string, uint64_t> get_fallback_stats() {
  std::lock_guard<std::mutex> g(g_mu);
  return g_fallback;
}
void reset_stats() {
  std::lock_guard<std::mutex> g(g_mu);
  g_native.clear();
  g_fallback.clear();
}
void trace_start() {
  std::lock_guard<std::mutex> g(g_mu);
  g_trace.clear();
  g_tracing = true;
  npu_host_set_trace(&trace_cb, nullptr);
}
std::vector<TraceRec> trace_stop() {
  npu_host_set_trace(nullptr, nullptr);
  std::lock_guard<std::mutex> g(g_mu);
  g_tracing = false;
  std::vector<TraceRec> r;
  r.swap(g_trace);
  return r;
}

// ------------------------------------------------------------- fallback --
namespace {

bool is_compressed(const at::Tensor &t) {
  auto l = t.layout();
  return l == at::kSparseCsr || l == at::kSparseCsc || l == at::kSparseBsr || l == at::kSparseBsc;
}

struct AliasMap {
  // npu StorageImpl -> CPU alias storage; and reverse
  std::unordered_map<c10::StorageImpl *, c10::Storage> fwd;
  std::unordered_map<c10::StorageImpl *, c10::Storage> rev;  // cpu alias impl -> npu storage

  c10::Storage alias_of(const c10::Storage &npu) {
    auto it = fwd.find(npu.unsafeGetStorageImpl());
    if (it != fwd.end()) return it->second;
    auto *keep = new c10::Storage(npu);
    void *data = const_cast<void *>(npu.data());
    c10::DataPtr dp(data, keep, [](void *ctx) { delete static_cast<c10::Storage *>(ctx); }, c10::Device(c10::kCPU));
    c10::Storage cpu(c10::Storage::use_byte_size_t(), npu.nbytes(), std::move(dp), c10::GetCPUAllocator(), true);
    fwd[npu.unsafeGetStorageImpl()] = cpu;
    rev[cpu.unsafeGetStorageImpl()] = npu;
    return cpu;
  }

  // rebuild a sparse container around converted member tensors, without dispatching (a dispatched factory
  // with an npu device would come back here)
  at::Tensor sparse_like(const at::Tensor &t, c10::Device dev, bool to_npu_side) {
    auto conv = [&](const at::Tensor &x) { return to_npu_side ? to_npu(x) : to_cpu(x); };
    if (t.layout() == at::kSparse) {
      auto *src = static_cast<at::SparseTensorImpl *>(t.unsafeGetTensorImpl());
      auto key = to_npu_side ? c10::DispatchKey::SparsePrivateUse1 : c10::DispatchKey::SparseCPU;
      auto r = at::detail::make_tensor<at::SparseTensorImpl>(c10::DispatchKeySet(key), t.dtype());
      auto *dst = static_cast<at::SparseTensorImpl *>(r.unsafeGetTensorImpl());
      dst->raw_resize_(src->sparse_dim(), src->dense_dim(), t.sizes());
      dst->set_indices_and_values_unsafe(conv(src->indices()), conv(src->values()));
      dst->set_coalesced(src->coalesced());
      return r;
    }
    auto *src = static_cast<at::SparseCsrTensorImpl *>(t.unsafeGetTensorImpl());
    auto key = to_npu_side ? c10::DispatchKey::SparseCsrPrivateUse1 : c10::DispatchKey::SparseCsrCPU;
    auto r = at::detail::make_tensor<at::SparseCsrTensorImpl>(c10::DispatchKeySet(key), dev, t.layout(), t.dtype());
    static_cast<at::SparseCsrTensorImpl *>(r.unsafeGetTensorImpl())
        ->set_member_tensors(conv(src->compressed_indices()), conv(src->plain_indices()), conv(src->values()), t.sizes());
    return r;
  }

  at::Tensor to_cpu(const at::Tensor &t) {
    if (!t.defined() || t.device().type() != kNPU) return t;
    if (t.is_sparse() || is_compressed(t)) return sparse_like(t, c10::Device(c10::kCPU), false);
    TORCH_CHECK(t.layout() == at::kStrided, "npu fallback: only strided npu tensors are supported");
    c10::Storage cpu = alias_of(t.storage());
    auto r = at::detail::make_tensor<c10::TensorImpl>(std::move(cpu), c10::DispatchKeySet(c10::DispatchKey::CPU), t.dtype());
    r.unsafeGetTensorImpl()->set_sizes_and_strides(t.sizes(), t.strides(), t.storage_offset());
    if (t.is_conj()) r._set_conj(true);
    if (t.is_neg()) r._set_neg(true);
    return r;
  }

  at::Tensor to_npu(const at::Tensor &t) {
    if (!t.defined() || t.device().type() != c10::DeviceType::CPU) return t;
    if (t.is_sparse() || is_compressed(t)) return sparse_like(t, c10::Device(kNPU, 0), true);
    if (t.layout() != at::kStrided || t.is_quantized()) {
      TORCH_CHECK(false, "npu fallback: CPU kernel returned a non-strided tensor (layout ", t.layout(),
                  "), which the npu backend cannot represent");
    }
    c10::Storage st;
    auto it = rev.find(t.storage().unsafeGetStorageImpl());
    if (it != rev.end()) st = it->second;
    else st = wrap_cpu_storage_as_npu(t.storage());
    auto r = at::detail::make_tensor<c10::TensorImpl>(std::move(st), c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                                                      t.dtype());
    r.unsafeGetTensorImpl()->set_sizes_and_strides(t.sizes(), t.strides(), t.storage_offset());
    if (t.is_conj()) r._set_conj(true);
    if (t.is_neg()) r._set_neg(true);
    return r;
  }

  // after the CPU kernel: propagate storage reallocation/metadata of a mutated npu tensor
  void sync_back(const at::Tensor &npu, const at::Tensor &cpu) {
    if (!npu.defined() || !cpu.defined() || npu.device().type() != kNPU) return;
    c10::StorageImpl *ns = npu.storage().unsafeGetStorageImpl();
    c10::StorageImpl *cs = cpu.storage().unsafeGetStorageImpl();
    auto it = fwd.find(ns);
    if (it != fwd.end() && it->second.unsafeGetStorageImpl() == cs) {
      if (cs->data() != ns->data() || cs->nbytes() != ns->nbytes()) {
        // the CPU kernel reallocated (resize_) the alias storage: adopt its memory
        c10::Storage adopted = wrap_cpu_storage_as_npu(cpu.storage());
        ns->set_data_ptr_noswap(std::move(adopted.unsafeGetStorageImpl()->mutable_data_ptr()));
        ns->set_nbytes(cs->nbytes());
      }
    } else {
      // set_() to a different storage
      c10::Storage st;
      auto r = rev.find(cs);
      st = r != rev.end() ? r->second : wrap_cpu_storage_as_npu(cpu.storage());
      npu.unsafeGetTensorImpl()->set_storage_keep_dtype(st);
    }
    if (!npu.sizes().equals(cpu.sizes()) || !npu.strides().equals(cpu.strides()) ||
        npu.storage_offset() != cpu.storage_offset())
      npu.unsafeGetTensorImpl()->set_sizes_and_strides(cpu.sizes(), cpu.strides(), cpu.storage_offset());
  }
};

bool is_write_alias(const c10::AliasInfo *ai) { return ai && ai->isWrite(); }

}  // namespace

void npu_fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack) {
  const auto &schema = op.schema();
  {
    std::lock_guard<std::mutex> g(g_mu);
    const auto &n = schema.operator_name();
    g_fallback[n.overload_name.empty() ? n.name : n.name + "." + n.overload_name]++;
  }
  const size_t nargs = schema.arguments().size();
  const size_t nrets = schema.returns().size();
  const size_t base = stack->size() - nargs;
  AliasMap am;

  // original npu tensors of mutable arguments: (arg index, original, cpu alias)
  struct Mut { size_t idx; at::Tensor npu, cpu; };
  std::vector<Mut> muts;
  std::vector<at::IValue> orig_args(stack->begin() + base, stack->end());

  for (size_t i = 0; i < nargs; i++) {
    at::IValue &iv = (*stack)[base + i];
    const bool mut = is_write_alias(schema.arguments()[i].alias_info());
    if (iv.isTensor()) {
      at::Tensor t = iv.toTensor();
      if (t.defined() && t.device().type() == kNPU) {
        at::Tensor c = am.to_cpu(t);
        if (mut) muts.push_back({i, t, c});
        iv = c;
      }
    } else if (iv.isTensorList()) {
      auto lst = iv.toTensorList();
      c10::List<at::Tensor> out;
      out.reserve(lst.size());
      for (size_t j = 0; j < lst.size(); j++) {
        at::Tensor t = lst.get(j);
        at::Tensor c = am.to_cpu(t);
        if (mut && t.defined() && t.device().type() == kNPU) muts.push_back({i, t, c});
        out.push_back(c);
      }
      iv = out;
    } else if (iv.isOptionalTensorList()) {
      auto lst = iv.toOptionalTensorList();
      c10::List<std::optional<at::Tensor>> out;
      for (size_t j = 0; j < lst.size(); j++) {
        std::optional<at::Tensor> t = lst.get(j);
        if (t.has_value()) out.push_back(am.to_cpu(*t));
        else out.push_back(std::nullopt);
      }
      iv = out;
    } else if (iv.isDevice()) {
      if (iv.toDevice().type() == kNPU) iv = c10::Device(c10::kCPU);
    }
  }

  op.callBoxed(stack);
  const std::string &opn = schema.operator_name().name;
  const bool relayout = opn.rfind("aten::linalg_", 0) == 0 || opn == "aten::triangular_solve";

  // sync mutated arguments (resize / set_)
  for (auto &m : muts) am.sync_back(m.npu, m.cpu);

  // wrap results
  const size_t rbase = stack->size() - nrets;
  for (size_t i = 0; i < nrets; i++) {
    at::IValue &iv = (*stack)[rbase + i];
    const c10::AliasInfo *ai = schema.returns()[i].alias_info();
    if (iv.isTensor()) {
      at::Tensor t = iv.toTensor();
      if (is_write_alias(ai)) {
        // in-place / out=: return the original npu argument with the same alias set
        bool found = false;
        for (size_t a = 0; a < nargs && !found; a++) {
          const c10::AliasInfo *aa = schema.arguments()[a].alias_info();
          if (aa && aa->isWrite() && aa->beforeSets() == ai->beforeSets() && orig_args[a].isTensor()) {
            iv = orig_args[a];
            found = true;
          }
        }
        if (!found) iv = am.to_npu(t);
      } else {
        // LAPACK-backed results come back column-major (innermost dim strided): every later NPU op on them would
        // stream one element per VXU row (columns at stride 0 / 1), so they are made row-major here, on the CPU
        if (relayout && t.defined() && t.dim() >= 2 && !t.is_contiguous() && t.stride(-1) != 1) t = t.contiguous();
        iv = am.to_npu(t);
      }
    } else if (iv.isTensorList()) {
      if (is_write_alias(ai)) {
        bool found = false;
        for (size_t a = 0; a < nargs && !found; a++) {
          const c10::AliasInfo *aa = schema.arguments()[a].alias_info();
          if (aa && aa->isWrite() && aa->beforeSets() == ai->beforeSets() && orig_args[a].isTensorList()) {
            iv = orig_args[a];
            found = true;
          }
        }
        if (found) continue;
      }
      auto lst = iv.toTensorList();
      c10::List<at::Tensor> out;
      out.reserve(lst.size());
      for (size_t j = 0; j < lst.size(); j++) out.push_back(am.to_npu(lst.get(j)));
      iv = out;
    }
  }
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) { m.fallback(torch::CppFunction::makeFromBoxedFunction<&npu_fallback>()); }
TORCH_LIBRARY_IMPL(_, SparsePrivateUse1, m) { m.fallback(torch::CppFunction::makeFromBoxedFunction<&npu_fallback>()); }
TORCH_LIBRARY_IMPL(_, SparseCsrPrivateUse1, m) { m.fallback(torch::CppFunction::makeFromBoxedFunction<&npu_fallback>()); }

// Sparse accessors have CompositeExplicitAutograd defaults that reject non-CPU/CUDA sparse tensors and would
// shadow the backend fallback; route them to it explicitly.
#define TNPU_SPARSE_ROUTE(op) m.impl(op, torch::CppFunction::makeFromBoxedFunction<&npu_fallback>())
TORCH_LIBRARY_IMPL(aten, SparsePrivateUse1, m) {
  for (const char *op : {"is_coalesced", "_nnz", "sparse_dim", "dense_dim", "_dimI", "_dimV", "indices", "values",
                         "_indices", "_values", "_coalesced_", "coalesce", "_coalesce"})
    TNPU_SPARSE_ROUTE(op);
}
TORCH_LIBRARY_IMPL(aten, SparseCsrPrivateUse1, m) {
  for (const char *op : {"crow_indices", "col_indices", "ccol_indices", "row_indices", "values", "_nnz", "sparse_dim",
                         "dense_dim"})
    TNPU_SPARSE_ROUTE(op);
}
#undef TNPU_SPARSE_ROUTE

}  // namespace tnpu
