"""W4A8 quantisation: block-32 INT4 weights (fp16 scales) x block-32 INT8
activations quantised on the fly by the NPU's vector unit (QUANT_Q8), with the
block-scaled INT8 x INT4 GEMM."""
import torch
import torch.nn as nn

QBLK = 32


def quantize_weight_q4(w: torch.Tensor):
    """Quantise a [N, K] float weight to (qweight uint8 [N, ceil(K/2)], scales fp16 [N, ceil(K/32)]).

    Symmetric Q4_0-style blocks of 32 along K: scale = (signed value of largest
    magnitude) / -8, q = clamp(rne(w / scale), -8, 7); element 2i of a row is in
    the low nibble of byte i (two's complement)."""
    return torch.ops.npu.quantize_q4(w.detach())


def dequantize_weight_q4(qweight: torch.Tensor, scales: torch.Tensor, K: int) -> torch.Tensor:
    q = qweight.cpu()
    lo = (q & 15).to(torch.int8)
    hi = (q >> 4).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    w = torch.stack([lo, hi], -1).reshape(q.shape[0], -1)[:, :K].float()
    s = scales.cpu().float().repeat_interleave(QBLK, dim=1)[:, :K]
    return w * s


def linear_w4a8(x, qweight, scales, bias=None):
    return torch.ops.npu.linear_w4a8(x, qweight, scales, bias)


class Q4Linear(nn.Module):
    """Drop-in replacement for nn.Linear with W4A8 execution on the NPU."""

    def __init__(self, in_features, out_features, bias=True, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        kb, nb = (in_features + 1) // 2, (in_features + QBLK - 1) // QBLK
        self.register_buffer("qweight", torch.zeros(out_features, kb, dtype=torch.uint8, device=device))
        self.register_buffer("scales", torch.zeros(out_features, nb, dtype=torch.float16, device=device))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32, device=device))
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, lin: nn.Linear) -> "Q4Linear":
        m = cls(lin.in_features, lin.out_features, lin.bias is not None, device=lin.weight.device)
        qw, sw = quantize_weight_q4(lin.weight)
        m.qweight.copy_(qw)
        m.scales.copy_(sw)
        if lin.bias is not None:
            m.bias.copy_(lin.bias.detach().float())
        return m

    def forward(self, x):
        return torch.ops.npu.linear_w4a8(x, self.qweight, self.scales, self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, W4A8"


def quantize_model_(model: nn.Module, skip=("lm_head",), min_in_features=QBLK) -> nn.Module:
    """Replace every nn.Linear (except names containing an entry of `skip`) by a Q4Linear, in place."""
    targets = []
    for name, mod in model.named_modules():
        for cname, child in mod.named_children():
            full = f"{name}.{cname}" if name else cname
            if isinstance(child, nn.Linear) and child.in_features >= min_in_features and not any(s in full for s in skip):
                targets.append((mod, cname, child))
    for parent, cname, child in targets:
        setattr(parent, cname, Q4Linear.from_linear(child))
    return model
