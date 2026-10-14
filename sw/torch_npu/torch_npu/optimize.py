"""Optional graph-level rewrites that map composite PyTorch modules onto fused
NPU microprograms (currently: RMSNorm -> one VEC descriptor)."""
import torch
import torch.nn as nn


class _FusedRMSNorm(nn.Module):
    def __init__(self, src: nn.Module, offset: float, eps: float):
        super().__init__()
        self.weight = src.weight
        self.offset = offset
        self.eps = eps

    def forward(self, x):
        return torch.ops.npu.rms_norm(x, self.weight, self.eps, self.offset)


def _rmsnorm_kind(mod: nn.Module):
    """Return (offset, eps) for HF-style RMSNorm modules we can fuse, else None."""
    name = type(mod).__name__
    if not name.endswith("RMSNorm") or "Gated" in name:
        return None
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 1:
        return None
    eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
    if eps is None:
        return None
    src = type(mod).forward
    try:
        import inspect
        code = inspect.getsource(src) + inspect.getsource(type(mod))
    except Exception:
        return None
    # zero-centred weights (Gemma / Qwen3-Next / Qwen3.5 style): output * (1 + weight)
    offset = 1.0 if "1.0 + self.weight" in code or "1 + self.weight" in code else 0.0
    return offset, float(eps)


def optimize_model_(model: nn.Module) -> nn.Module:
    """Replace recognised RMSNorm modules with the fused NPU kernel (in place)."""
    targets = []
    for name, mod in model.named_modules():
        for cname, child in mod.named_children():
            k = _rmsnorm_kind(child)
            if k is not None:
                targets.append((mod, cname, child, k))
    for parent, cname, child, (offset, eps) in targets:
        setattr(parent, cname, _FusedRMSNorm(child, offset, eps))
    return model
