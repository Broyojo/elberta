"""PyTorch backend for the edge-LLM SoC NPU: device "npu" (PrivateUse1).

    import torch, torch_npu
    x = torch.randn(4, 4, device="npu")
    torch_npu.stats()            # per-op NPU work: descriptors, bytes, MACs
    torch_npu.fallback_stats()   # ops that ran on the CPU (zero-copy fallback)
"""
import contextlib

import torch

if torch._C._get_privateuse1_backend_name() != "npu":
    torch.utils.rename_privateuse1_backend("npu")

from . import _C  # noqa: E402  (registers allocator, kernels and the CPU fallback)
from . import _device  # noqa: E402

if not hasattr(torch, "npu"):
    torch._register_device_module("npu", _device)
    torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=True, for_packed_sequence=True,
                                                          for_storage=True)

from .quant import Q4Linear, dequantize_weight_q4, linear_w4a8, quantize_model_, quantize_weight_q4  # noqa: E402,F401
from .optimize import optimize_model_  # noqa: E402,F401

device = torch.device("npu", 0)
_STAT_KEYS = ("calls", "descs", "bytes_rd", "bytes_wr", "macs", "fmacs", "vec_elems")


def stats(total: bool = True) -> dict:
    """Per native op: calls and the NPU work they issued, read from the NPU
    performance counters around each kernel (descs = descriptors executed,
    bytes_rd/bytes_wr = DMA bytes, macs = INT MACs, fmacs = FP MACs,
    vec_elems = VXU lane-ops).  With total=True a "_total" entry is added."""
    s = _C._stats()
    if total:
        tot = {k: 0 for k in _STAT_KEYS}
        for v in s.values():
            for k in _STAT_KEYS:
                tot[k] += v[k]
        s["_total"] = tot
    return s


def fallback_stats() -> dict:
    """Ops that ran through the zero-copy CPU fallback: {op: calls}."""
    return _C._fallback_stats()


def reset_stats() -> None:
    _C._reset_stats()


def set_native_enabled(on: bool) -> None:
    """Globally enable/disable native NPU kernels (disabled = everything via CPU fallback)."""
    _C._set_native_enabled(bool(on))


def disable_op(name: str, disabled: bool = True) -> None:
    """Route one native op (e.g. "aten::mm") to the CPU fallback."""
    _C._set_op_disabled(name, disabled)


def perf_counters() -> dict:
    names = ["cycles_busy", "bytes_rd", "bytes_wr", "macs", "fmacs", "vec_elems", "descs", "tlb_misses"]
    return dict(zip(names, _C._perf_counters()))


def set_threads(n: int) -> None:
    """Host emulation only: OpenMP threads used by the functional model (0 = default)."""
    _C._set_threads(int(n))


TRACE_FIELDS = ("op", "opcode", "fn", "flags", "x", "M", "N", "K", "batch", "bytes_rd", "bytes_wr", "macs", "fmacs",
                "vec_elems")


@contextlib.contextmanager
def trace(records: list):
    """Collect one record per executed NPU descriptor (host emulation):
        with torch_npu.trace(recs): model(x)
    Each record is a dict with TRACE_FIELDS (op = the ATen/npu op that issued it)."""
    _C._trace_start()
    try:
        yield records
    finally:
        records.extend(dict(zip(TRACE_FIELDS, r)) for r in _C._trace_stop())


# ---------------------------------------------------------------------------
# Name-compatibility shim: Hugging Face transformers (and others) detect an
# importable package called `torch_npu` and assume Huawei Ascend's extension;
# transformers imports `torch_npu.npu_fusion_attention` at module load.  Provide
# the symbol so imports succeed; it is never used with attn_implementation="sdpa".
def npu_fusion_attention(*args, **kwargs):
    raise NotImplementedError("npu_fusion_attention is an Ascend torch_npu API; this backend implements "
                              "attention via torch.nn.functional.scaled_dot_product_attention "
                              "(use attn_implementation='sdpa')")
