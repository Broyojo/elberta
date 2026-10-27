"""PyTorch fake-quant emulation of the edge-LLM NPU numerics (see npu/include/npu_isa.h).

What is emulated
----------------
* Weights: block-32 (along the input/reduction dim) integer weights with one fp16 scale per block.
    - Q4: int4 two's complement in [-8, 7] (GGML Q4_0 layout/semantics: x ~= d * q).
    - Q8: int8 in [-127, 127] (GGML Q8_0).
* Activations (A8): dynamic per-token block-32 quantisation exactly as the VXU microprogram
  ``quant_q8`` (sw/ucode/npu_ucode.py) does it:
      mx = fp32(amax32 * fp32(1/127))           (RNE fp32 multiply)
      s  = fp16(mx)                             (RNE, subnormals kept, overflow -> inf)
      r  = rcp(s)                               (TBLRCP 9-bit seed + 2 Newton steps, fused FMAs; r=0 if s==0)
      q  = clamp(rne(fp32(x * r)), -127, 127)
  ``rcp`` is reproduced bit-exactly through a 65536-entry table indexed by the fp16 bit pattern
  of s (s is always an fp16 value), built from a float64 emulation of the uop sequence
  (validated against the functional model in eval/validate_numerics.py).
* GEMM: acc = fma(float(int_dot_32), fp32(sa*sb), acc) sequentially over blocks.
    - ``mode='exact'``: that exact recurrence (block loop, fma emulated in float64 -> fp32).
    - ``mode='fast'``  (default): dequantise both operands (exact in fp32) and do one fp32 matmul.
      Every product is the same, only the fp32 summation order/rounding differs
      (relative error ~1e-7, measured in validate_numerics.py), irrelevant for model quality.
* Attention (KV8 + P8), applied through a custom HF attention function ``npu_attention``:
    - Q: int8 block-32 along head_dim (same quantiser as activations).
    - K cache: int8, fp16 scale per 32 elements of head_dim per token.
    - V cache: int8, one fp16 scale per token per head (amax over head_dim).
    - scores = Q8 . K8 (block-scaled), * scaling, (+softcap), + mask, softmax in fp32.
    - P' = P * v_scale[token];  P' quantised to int8 in blocks of 32 tokens (fp32 scales); out = P'8 . V8.
  The DeltaNet (linear-attention) layers only get their projections quantised.

Everything else (norms, RoPE, activations, softmax, recurrences, residual adds) runs in fp32,
matching the fp32 vector unit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QBLK = 32
C127 = float(np.float32(1.0 / 127.0))  # float32(1/127), as encoded in the quant_q8 uop constant


# ----------------------------------------------------------------------------------------------
# Bit-exact reciprocal of every fp16 value (the VXU rcp macro), float64 emulation of fused FMAs.
# ----------------------------------------------------------------------------------------------
def _rcp_table_seed(i):
    return np.round(512.0 / (1.0 + (i + 0.5) / 128.0)).astype(np.int64)  # llround (no .5 ties here)


def _tblrcp(a32: np.ndarray) -> np.ndarray:
    """Seed reciprocal (TBLRCP) for float32 inputs (normal/zero/inf only needed here)."""
    u = a32.view(np.uint32)
    sgn = u & np.uint32(0x80000000)
    e = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
    m = (u & np.uint32(0x7FFFFF)).astype(np.int64)
    t = _rcp_table_seed(m >> 16)
    re = -(e - 127) - 1
    v = np.ldexp(t.astype(np.float64), (re - 8)).astype(np.float32)
    out = (v.view(np.uint32) | sgn).view(np.float32)
    out = np.where(re < -126, (sgn).view(np.float32), out)
    out = np.where(e == 0, (sgn | np.uint32(0x7F800000)).view(np.float32), out)
    out = np.where(e == 0xFF, np.where(m != 0, np.float32(np.nan), sgn.view(np.float32)), out)
    return out.astype(np.float32)


def _fma32(a, b, c):
    """fp32 fused multiply-add via float64 (product exact in f64 for the operand widths used)."""
    return (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)


def vxu_rcp_np(a32: np.ndarray) -> np.ndarray:
    a32 = a32.astype(np.float32)
    one = np.float32(1.0)
    with np.errstate(all="ignore"):
        y0 = _tblrcp(a32)
        e = _fma32(-a32, y0, one)
        y = _fma32(y0, e, y0)
        e = _fma32(-a32, y, one)
        y = _fma32(y, e, y)
        y = np.where(np.isnan(y), y0, y).astype(np.float32)
    return y


def _build_rcp16():
    h = np.arange(65536, dtype=np.uint32).astype(np.uint16).view(np.float16)
    a = h.astype(np.float32)
    r = vxu_rcp_np(a)
    r = np.where(a == 0, np.float32(0.0), r)  # quant_q8: SEL(s==0) -> 0
    r = np.where(np.isnan(a), np.float32(0.0), r)
    return torch.from_numpy(r.astype(np.float32))


RCP16 = _build_rcp16()  # float32[65536] indexed by fp16 bit pattern


def f16_bits(s16: torch.Tensor) -> torch.Tensor:
    return s16.view(torch.int16).to(torch.int64) & 0xFFFF


# ----------------------------------------------------------------------------------------------
# Activation quantiser (VXU quant_q8): per-row blocks of `blk` along the last dim.
# ----------------------------------------------------------------------------------------------
def quant_q8(x: torch.Tensor, blk: int = QBLK):
    """Returns (q float32 holding ints in [-127,127], scale fp16) with q shape == x shape,
    scale shape == x.shape[:-1] + (ceil(K/blk),).  Zero padding of the last partial block."""
    x = x.float()
    K = x.shape[-1]
    nb = (K + blk - 1) // blk
    pad = nb * blk - K
    xp = F.pad(x, (0, pad)) if pad else x
    xb = xp.reshape(*x.shape[:-1], nb, blk)
    mx = xb.abs().amax(-1) * C127  # fp32 RNE multiply
    s = mx.half()  # RNE to fp16
    r = RCP16[f16_bits(s)]
    q = torch.round(xb * r.unsqueeze(-1)).clamp_(-127.0, 127.0)  # torch.round = half-to-even
    q = q.reshape(*x.shape[:-1], nb * blk)
    if pad:
        q = q[..., :K]
    return q, s


def dequant_blocks(q: torch.Tensor, s: torch.Tensor, blk: int = QBLK) -> torch.Tensor:
    K = q.shape[-1]
    nb = s.shape[-1]
    pad = nb * blk - K
    qp = F.pad(q, (0, pad)) if pad else q
    out = (qp.reshape(*q.shape[:-1], nb, blk) * s.float().unsqueeze(-1)).reshape(*q.shape[:-1], nb * blk)
    return out[..., :K] if pad else out


def fake_quant_act(x: torch.Tensor, blk: int = QBLK) -> torch.Tensor:
    q, s = quant_q8(x, blk)
    return dequant_blocks(q, s, blk)


def fake_quant_act_f32scale(x: torch.Tensor, blk: int = QBLK) -> torch.Tensor:
    """Block-32 int8 with fp32 scales (attention P': p * v_scale / 127 is far below the fp16 normal range at long
    context).  The reciprocal is exact here; the NPU's is a 2-step Newton rcp (<= 1 ulp), so this is not bit-exact."""
    x = x.float()
    K = x.shape[-1]
    nb = (K + blk - 1) // blk
    pad = nb * blk - K
    xp = F.pad(x, (0, pad)) if pad else x
    xb = xp.reshape(*x.shape[:-1], nb, blk)
    s = xb.abs().amax(-1) * C127
    r = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    q = torch.round(xb * r.unsqueeze(-1)).clamp_(-127.0, 127.0)
    out = (q * s.unsqueeze(-1)).reshape(*x.shape[:-1], nb * blk)
    return out[..., :K] if pad else out


# ----------------------------------------------------------------------------------------------
# Weight quantisers (offline).  W: [N, K] (nn.Linear layout), blocks along K.
# All return (q int8 [N,K], d fp16 [N, K/32]).
# ----------------------------------------------------------------------------------------------
def _blocks(W: torch.Tensor, blk=QBLK):
    N, K = W.shape
    assert K % blk == 0, f"K={K} not a multiple of {blk}"
    return W.float().reshape(N, K // blk, blk)


def quant_w_q4_rtn(W: torch.Tensor):
    """GGML Q4_0 reference: d = max/-8 where max is the signed value of largest |x|;
    q = clamp(round(x/d), -8, 7)  (round-half-even; GGML rounds half up -- immaterial)."""
    Wb = _blocks(W)
    idx = Wb.abs().argmax(-1, keepdim=True)
    mx = torch.gather(Wb, -1, idx).squeeze(-1)
    d = (mx / -8.0).half()
    df = d.float()
    inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
    q = torch.round(Wb * inv.unsqueeze(-1)).clamp_(-8, 7)
    return q.reshape(W.shape).to(torch.int8), d


def quant_w_q8(W: torch.Tensor):
    """GGML Q8_0: d = amax/127, q = round(x/d)."""
    Wb = _blocks(W)
    d = (Wb.abs().amax(-1) / 127.0).half()
    df = d.float()
    inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
    q = torch.round(Wb * inv.unsqueeze(-1)).clamp_(-127, 127)
    return q.reshape(W.shape).to(torch.int8), d


def _q4_err(Wb, d, imp):
    df = d.float().unsqueeze(-1)
    inv = torch.where(df != 0, 1.0 / df, torch.zeros_like(df))
    q = torch.round(Wb * inv).clamp_(-8, 7)
    err = ((Wb - q * df) ** 2 * imp).sum(-1)
    return err, q


def quant_w_q4_search(W: torch.Tensor, imp: torch.Tensor | None = None, ngrid: int = 40, chunk: int = 8192):
    """Improved Q4_0 in the *same* format: per-block search over candidate scales
    d = max/(-8) * f, f in a grid, plus the alternative +7 mapping, followed by a weighted
    least-squares refit of d for the chosen integer vector, minimising
    sum_i imp_i (x_i - d q_i)^2 (imp = E[a_i^2] from calibration, "imatrix"; 1 if None)."""
    N, K = W.shape
    Wb_all = _blocks(W)
    if imp is None:
        imp_b = torch.ones(1, K // QBLK, QBLK)
    else:
        imp_b = imp.float().clamp_min(1e-12).reshape(1, K // QBLK, QBLK)
        imp_b = imp_b / imp_b.mean()
    qs, ds = [], []
    for n0 in range(0, N, chunk):
        Wb = Wb_all[n0:n0 + chunk]
        idx = Wb.abs().argmax(-1, keepdim=True)
        mx = torch.gather(Wb, -1, idx).squeeze(-1)
        best_err = None
        best_d = None
        cands = []
        for i in range(ngrid + 1):
            f = 0.75 + 0.35 * i / ngrid  # 0.75 .. 1.10
            cands.append(mx / -8.0 * f)
            cands.append(mx / 7.0 * f)
        for dc in cands:
            d = dc.half()
            err, q = _q4_err(Wb, d, imp_b)
            # least-squares refit of the scale for this integer vector
            num = (imp_b * Wb * q).sum(-1)
            den = (imp_b * q * q).sum(-1)
            d2 = torch.where(den > 0, num / den.clamp_min(1e-30), d.float()).half()
            err2, q2 = _q4_err(Wb, d2, imp_b)
            use2 = err2 < err
            err = torch.where(use2, err2, err)
            d = torch.where(use2, d2, d)
            if best_err is None:
                best_err, best_d = err, d
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_d = torch.where(better, d, best_d)
        _, q = _q4_err(Wb, best_d, imp_b)
        qs.append(q.reshape(-1, K).to(torch.int8))
        ds.append(best_d)
    return torch.cat(qs), torch.cat(ds)


def dequant_w(q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    N, K = q.shape
    return (q.float().reshape(N, K // QBLK, QBLK) * d.float().unsqueeze(-1)).reshape(N, K)


def is_q4_representable(W: torch.Tensor, tol: float = 0.0):
    """Fraction of blocks of W that are exactly d*q with q in [-8,7] and d an fp16 value
    (checked with the GGML scale d = max/-8 and the +7 variant), and the relative error of the
    RTN re-quantisation."""
    Wb = _blocks(W)
    best = None
    for den in (-8.0, 7.0):
        idx = Wb.abs().argmax(-1, keepdim=True)
        mx = torch.gather(Wb, -1, idx).squeeze(-1)
        d = (mx / den).half().float().unsqueeze(-1)
        inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
        q = torch.round(Wb * inv).clamp(-8, 7)
        e = (Wb - q * d).abs().amax(-1)
        best = e if best is None else torch.minimum(best, e)
    rel = best / Wb.abs().amax(-1).clamp_min(1e-30)
    return (rel <= tol).float().mean().item(), rel.max().item(), rel.mean().item()


# ----------------------------------------------------------------------------------------------
# Exact block-sequential GEMM (reference) and fast fake-quant GEMM.
# ----------------------------------------------------------------------------------------------
def gemm_exact(qa: torch.Tensor, sa: torch.Tensor, qw: torch.Tensor, sw: torch.Tensor) -> torch.Tensor:
    """qa [M,K] ints (any dtype), sa fp16 [M,nb]; qw [N,K] ints, sw fp16 [N,nb] -> fp32 [M,N].
    acc = fma(float(dot_blk), fp32(sa*sb), acc) over blocks in ascending order."""
    M, K = qa.shape
    N = qw.shape[0]
    nb = K // QBLK
    acc = torch.zeros(M, N, dtype=torch.float32)
    qa64 = qa.to(torch.float64)
    qw64 = qw.to(torch.float64)
    for b in range(nb):
        sl = slice(b * QBLK, (b + 1) * QBLK)
        dot = qa64[:, sl] @ qw64[:, sl].T  # exact integer (|dot| < 2^53)
        dot32 = dot.float()  # exact (|dot| <= 32*127*127 < 2^24)
        s = (sa[:, b].float().unsqueeze(1) * sw[:, b].float().unsqueeze(0))  # fp32 RNE (exact for fp16 inputs)
        acc = (dot32.double() * s.double() + acc.double()).float()
    return acc


# ----------------------------------------------------------------------------------------------
# Module wrappers
# ----------------------------------------------------------------------------------------------
@dataclass
class NPUConfig:
    w_bits: int | None = 4          # 4, 8 or None (keep float weights)
    a8: bool = True                 # dynamic A8 block-32 activations
    kv8: bool = True                # KV8 + P8 attention numerics
    method: str = "rtn"             # 'rtn' | 'search' | 'gptq' | 'qat' (weights already on the grid)
    lm_head_bits: int | None = 8    # lm_head / tied embedding output projection
    lm_head_a8: bool = True
    skip: tuple = ()                # module-name substrings to leave untouched
    extra: dict = field(default_factory=dict)

    def tag(self):
        w = "bf16" if self.w_bits is None else f"W{self.w_bits}"
        a = "A8" if self.a8 else "A16"
        kv = "KV8" if self.kv8 else "KV16"
        lm = "lmF" if self.lm_head_bits is None else f"lm{self.lm_head_bits}"
        mix = "-mix" if self.extra.get("mix") else ""
        return f"{w}{'-' + self.method if self.w_bits == 4 else ''}{mix}_{a}_{kv}_{lm}"


class NPULinear(nn.Module):
    """nn.Linear replacement: holds dequantised block-scaled weights (fp32, exact values) and
    applies the A8 activation quantiser on the input.  Output fp32 (+ fp32 bias)."""

    def __init__(self, weight_deq: torch.Tensor, bias: torch.Tensor | None, a8: bool, name: str = ""):
        super().__init__()
        self.register_buffer("weight", weight_deq.float().contiguous(), persistent=False)
        self.bias = None if bias is None else nn.Parameter(bias.detach().float(), requires_grad=False)
        self.a8 = a8
        self.in_features = weight_deq.shape[1]
        self.out_features = weight_deq.shape[0]
        self.name = name

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        if self.a8:
            x = fake_quant_act(x)
        y = F.linear(x, self.weight, self.bias)
        return y.to(dt) if dt != torch.float32 else y

    def extra_repr(self):
        return f"{self.in_features}->{self.out_features}, a8={self.a8}, name={self.name}"


def quantize_weight(W: torch.Tensor, bits: int | None, method: str = "rtn", imp=None, hessian=None,
                    qcache: dict | None = None, name: str = ""):
    if bits is None:
        return W.float()
    if qcache is not None and bits == 4 and method == "gptq":
        if name not in qcache:
            from gptq import gptq_q4  # noqa: lazy
            qcache[name] = gptq_q4(W, hessian)
            qcache["__dirty__"] = True
        q, d = qcache[name]
        return dequant_w(q, d)
    if bits == 8:
        q, d = quant_w_q8(W)
    elif method in ("rtn", "qat"):
        q, d = quant_w_q4_rtn(W)
    elif method == "search":
        q, d = quant_w_q4_search(W, imp)
    elif method == "gptq":
        from gptq import gptq_q4  # noqa: lazy
        q, d = gptq_q4(W, hessian)
    else:
        raise ValueError(method)
    return dequant_w(q, d)


def apply_npu_numerics(model: nn.Module, cfg: NPUConfig, stats: dict | None = None,
                       lm_head_names=("lm_head",), log=print, qcache: dict | None = None):
    """Replace every nn.Linear of the language model (decoder layers + lm_head) by NPULinear.
    stats: optional dict name -> {'imp': E[x^2] [K], 'H': X^T X [K,K]} from calibration.
    Vision/audio towers are left untouched (unused in text-only evaluation)."""
    replaced = 0
    names = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    for name, mod in names:
        if any(s in name for s in ("visual", "vision", "audio", "embed_vision", "embed_audio")):
            continue
        if any(s in name for s in cfg.skip):
            continue
        is_head = any(name.endswith(h) for h in lm_head_names)
        bits = cfg.lm_head_bits if is_head else cfg.w_bits
        if cfg.extra.get("mix") and not is_head and ".mlp." not in name and bits == 4:
            bits = 8  # mixed precision: MLP Q4, attention / DeltaNet projections Q8
        a8 = (cfg.lm_head_a8 if is_head else True) and cfg.a8
        st = (stats or {}).get(name, {})
        method = ("gptq" if cfg.extra.get("head_gptq") else "rtn") if is_head else cfg.method
        if is_head and bits != 4:
            method = "rtn"
        if bits == 4 and method in ("search", "gptq") and not st and not (qcache and name in qcache):
            log(f"[npu] no calibration stats for {name}; using unweighted search")
            method = "search"
        H = st.get("H")
        imp = torch.diag(H) / max(1, st.get("n", 1)) if H is not None else None
        Wq = quantize_weight(mod.weight.data, bits, method, imp=imp, hessian=H, qcache=qcache, name=name)
        new = NPULinear(Wq, mod.bias.data if mod.bias is not None else None, a8, name)
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, new)
        replaced += 1
    log(f"[npu] replaced {replaced} linears ({cfg.tag()})")
    return model


# ----------------------------------------------------------------------------------------------
# Attention numerics (KV8 / P8)
# ----------------------------------------------------------------------------------------------
import os as _os

_KV8_PARTS = _os.environ.get("NPU_KV8_PARTS", "qkvp")  # ablation knob: which attention operands are quantised
# KV cache precision study: NPU_KV_BITS=4 stores K as Q4_0 per token (fp16 scale per 32 of head_dim, the QK GEMM's
# int4 B operand) and V per NPU_V4 = 'tok' (int4, one scale per token per head, folded into P' as with KV8) or
# 'chan32' (int4 with a scale per channel per 32-token block, the P.V GEMM's int4 B scales; the newest, unfinished
# block stays int8 -- emulated as the trailing T mod 32 tokens)
_KV_BITS = int(_os.environ.get("NPU_KV_BITS", "8"))
_V4 = _os.environ.get("NPU_V4", "chan32")
# npu-llm --kv int4 (kv_rot on): q, k, v rotated per head by the Sylvester Hadamard H / sqrt(D) before the KV
# quantisers (symmetric int4, qmax 7: K per 32 of head_dim per token, V one scale per token), output rotated back
_KV_ROT = _os.environ.get("NPU_KV_ROT", "0") == "1"


def _hadamard(D: int) -> torch.Tensor:
    i = torch.arange(D)
    par = torch.tensor([[bin(int(a) & int(b)).count("1") & 1 for b in i] for a in i], dtype=torch.float32)
    return (1.0 - 2.0 * par) / (D ** 0.5)


def fake_quant_sym_lastdim(x: torch.Tensor, qmax: int, blk: int) -> torch.Tensor:
    """Symmetric int quantiser along the last dim in blocks of `blk`: d = amax / qmax (fp16), q = round(x / d)."""
    x = x.float()
    K = x.shape[-1]
    nb = (K + blk - 1) // blk
    pad = nb * blk - K
    xp = F.pad(x, (0, pad)) if pad else x
    xb = xp.reshape(*x.shape[:-1], nb, blk)
    d = (xb.abs().amax(-1) / qmax).half().float()
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(xb * inv.unsqueeze(-1)).clamp_(-qmax, qmax)
    out = (q * d.unsqueeze(-1)).reshape(*x.shape[:-1], nb * blk)
    return out[..., :K] if pad else out


def fake_quant_q4_lastdim(x: torch.Tensor, blk: int = QBLK) -> torch.Tensor:
    """Q4_0 RTN along the last dim in blocks of `blk` (d = signed max / -8 in fp16, q in [-8, 7])."""
    x = x.float()
    K = x.shape[-1]
    nb = (K + blk - 1) // blk
    pad = nb * blk - K
    xp = F.pad(x, (0, pad)) if pad else x
    xb = xp.reshape(*x.shape[:-1], nb, blk)
    idx = xb.abs().argmax(-1, keepdim=True)
    d = (torch.gather(xb, -1, idx).squeeze(-1) / -8.0).half().float()
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(xb * inv.unsqueeze(-1)).clamp_(-8, 7)
    out = (q * d.unsqueeze(-1)).reshape(*x.shape[:-1], nb * blk)
    return out[..., :K] if pad else out


def fake_quant_v4_chan32(v: torch.Tensor) -> torch.Tensor:
    """V [B,H,T,D]: Q4_0 per channel over complete 32-token blocks; the trailing T mod 32 tokens int8 per token."""
    T = v.shape[-2]
    full = (T // QBLK) * QBLK
    out = v.float().clone()
    if full:
        out[..., :full, :] = fake_quant_q4_lastdim(v[..., :full, :].float().transpose(-1, -2)).transpose(-1, -2)
    if full < T:
        out[..., full:, :] = fake_quant_act(v[..., full:, :].float(), blk=v.shape[-1])
    return out


def _repeat_kv(x, n):
    if n == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, n, s, d).reshape(b, h * n, s, d)


def npu_attention_core(query, key, value, attention_mask, scaling, softcap=None, kv8=True, n_rep=1):
    """query [B,Hq,S,D], key/value [B,Hkv,T,D(v)] (fp32).  Returns out [B,S,Hq,Dv] and P."""
    q = query.float()
    k = key.float()
    v = value.float()
    parts = _KV8_PARTS
    Hd = None
    if kv8 and _KV_ROT:
        Hd = _hadamard(q.shape[-1])
        q, k, v = q @ Hd, k @ Hd, v @ Hd
    if kv8 and _KV_ROT and _KV_BITS == 4:
        if "q" in parts:
            q = fake_quant_act(q)
        k = fake_quant_sym_lastdim(k, 7, QBLK) if "k" in parts else k
        vq = fake_quant_sym_lastdim(v, 7, v.shape[-1]) if "v" in parts else v
        vs = torch.ones(v.shape[:-1])
    elif kv8:
        if "q" in parts:
            q = fake_quant_act(q)                      # Q int8 block-32 along head_dim
        if "k" in parts:
            # K cache: scale per 32 of head_dim per token
            k = fake_quant_q4_lastdim(k) if _KV_BITS == 4 else fake_quant_act(k)
        if "v" in parts and _KV_BITS == 4 and _V4 == "chan32":
            vq, vs = fake_quant_v4_chan32(v), torch.ones(v.shape[:-1])  # scales on the B side: P' = P
        elif "v" in parts and _KV_BITS == 4:
            vq = fake_quant_q4_lastdim(v, blk=v.shape[-1])  # one Q4_0 scale per token per head
            vs = torch.ones(v.shape[:-1])
        elif "v" in parts:
            vq, vs = quant_q8(v, blk=v.shape[-1])      # V cache: one scale per token per head
            vs = vs.float()[..., 0]                    # [B,Hkv,T]
        else:
            vq, vs = v, torch.ones(v.shape[:-1])
    k = _repeat_kv(k, n_rep)
    scores = torch.matmul(q, k.transpose(-1, -2)) * scaling
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, float("-inf"))
        else:
            scores = scores + attention_mask[..., : scores.shape[-1]].float()
    p = torch.softmax(scores, dim=-1)
    if kv8:
        vs_r = _repeat_kv(vs.unsqueeze(-1), n_rep).squeeze(-1)  # [B,Hq,T]
        p2 = p * vs_r.unsqueeze(-2)                              # P' = P * v_scale[token]
        if "p" in parts:
            p2 = fake_quant_act_f32scale(p2)                     # int8, blocks of 32 tokens, fp32 scale
        out = torch.matmul(p2, _repeat_kv(vq, n_rep))            # V int8 values
    else:
        out = torch.matmul(p, _repeat_kv(v, n_rep))
    if Hd is not None:
        out = out @ Hd  # H symmetric and orthonormal: back to the original basis
    return out.transpose(1, 2).contiguous(), p


def make_hf_attention(kv8=True):
    def npu_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0,
                      softcap=None, sliding_window=None, **kwargs):
        n_rep = query.shape[1] // key.shape[1]
        if scaling is None:
            scaling = query.shape[-1] ** -0.5
        out, _ = npu_attention_core(query, key, value, attention_mask, scaling, softcap, kv8, n_rep)
        return out.to(query.dtype), None
    return npu_attention


def register_npu_attention():
    """Registers attn_implementation 'npu_kv8' (quantised) and 'npu_ref' (same code, fp32)."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, eager_mask
    AttentionInterface.register("npu_kv8", make_hf_attention(True))
    AttentionInterface.register("npu_ref", make_hf_attention(False))
    AttentionMaskInterface.register("npu_kv8", eager_mask)
    AttentionMaskInterface.register("npu_ref", eager_mask)


def set_attn_impl(model, impl):
    """Switch the attention implementation of an already-loaded model."""
    try:
        model.set_attn_implementation(impl)
    except Exception:
        for m in model.modules():
            if hasattr(m, "config") and hasattr(m.config, "_attn_implementation"):
                m.config._attn_implementation = impl
