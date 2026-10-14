// Python bindings: statistics, tracing and control of the npu backend.
#include <torch/extension.h>

#include "common.h"
#include "npu_host.h"
#include "npu_rocc.h"
#include "stats.h"

namespace py = pybind11;

PYBIND11_MODULE(_C, m) {
  m.doc() = "torch_npu native extension";
  m.def("_stats", [] {
    py::dict d;
    for (auto &kv : tnpu::get_native_stats()) {
      py::dict s;
      s["calls"] = kv.second.calls;
      s["descs"] = kv.second.descs;
      s["bytes_rd"] = kv.second.bytes_rd;
      s["bytes_wr"] = kv.second.bytes_wr;
      s["macs"] = kv.second.macs;
      s["fmacs"] = kv.second.fmacs;
      s["vec_elems"] = kv.second.vec_elems;
      d[py::str(kv.first)] = s;
    }
    return d;
  });
  m.def("_fallback_stats", [] {
    py::dict d;
    for (auto &kv : tnpu::get_fallback_stats()) d[py::str(kv.first)] = kv.second;
    return d;
  });
  m.def("_reset_stats", &tnpu::reset_stats);
  m.def("_set_native_enabled", &tnpu::set_native_enabled);
  m.def("_set_op_disabled", &tnpu::set_op_disabled);
  m.def("_trace_start", &tnpu::trace_start);
  m.def("_trace_stop", [] {
    py::list l;
    for (auto &t : tnpu::trace_stop()) {
      const auto &r = t.rec;
      l.append(py::make_tuple(t.op, r.opcode, r.fn, r.flags, r.x, r.M, r.N, r.K, r.batch, r.bytes_rd, r.bytes_wr, r.macs,
                              r.fmacs, r.vec_elems));
    }
    return l;
  });
  m.def("_perf_counters", [] {
    py::list l;
    for (unsigned i = 0; i < NPU_PERF_NUM; i++) l.append((uint64_t)npu_perf(i));
    return l;
  });
  m.def("_set_threads", [](int n) { npu_host_set_threads(n); });
  m.def("_is_emulated", [] { return (bool)npu_host_is_emulated(); });
}
