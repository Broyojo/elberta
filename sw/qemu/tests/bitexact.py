"""Bit-exactness of the NPU path across platforms: run a fixed set of native
torch_npu kernels on deterministic inputs (integer-derived, no RNG, no libm)
and print a SHA-256 of every output.  Run it under host emulation (x86-64 /
AArch64, functional model in-process) and on riscv64 under qemu-riscv64 (real
Xnpu instructions, functional model behind the instructions); the digests must
be identical, since the descriptors and the model are the same.

    python bitexact.py [--json out.json]           # host
    sw/qemu/rv python3 sw/qemu/tests/bitexact.py   # riscv64 (TORCH_NPU_DIR / PYTHONPATH -> riscv build)
"""
import argparse
import hashlib
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TORCH_NPU_DIR", os.path.join(HERE, "..", "..", "torch_npu")))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import torch_npu  # noqa: E402

NPU = "npu"


def det(*shape, dtype=torch.float32, scale=1.0, seed=1):
    """deterministic pseudo-random values (k/256)/3, k integer: IEEE division is correctly
    rounded on every platform, and the values are inexact so accumulation order matters"""
    n = 1
    for s in shape:
        n *= s
    i = torch.arange(n, dtype=torch.int64)
    v = ((i * 2654435761 + seed * 40503) % 1021) - 510  # integer arithmetic only
    return (v.to(torch.float32) / 768.0 * scale).reshape(shape).to(dtype)


def digest(t):
    t = t.detach().cpu().contiguous()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.dtype != torch.bool else t.numpy().tobytes()
                          ).hexdigest()[:16]


def cases():
    for dt in (torch.float32, torch.bfloat16):
        n = str(dt).split(".")[-1]
        a, b = det(64, 96, dtype=dt), det(96, 80, dtype=dt, seed=2)
        x = det(4, 7, 128, dtype=dt, seed=3)
        w = det(128, dtype=dt, seed=4, scale=0.5)
        yield f"mm_{n}", lambda: a.to(NPU) @ b.to(NPU)
        yield f"linear_{n}", lambda: F.linear(x.to(NPU), det(48, 128, dtype=dt, seed=5).to(NPU),
                                                    det(48, dtype=dt, seed=6).to(NPU))
        yield f"softmax_{n}", lambda: x.to(NPU).softmax(-1)
        yield f"log_softmax_{n}", lambda: x.to(NPU).log_softmax(-1)
        yield f"layer_norm_{n}", lambda: F.layer_norm(x.to(NPU), (128,), w.to(NPU), w.to(NPU))
        yield f"rms_norm_{n}", lambda: torch.ops.npu.rms_norm(x.to(NPU), w.to(NPU), 1e-6)
        yield f"silu_exp_tanh_{n}", lambda: F.silu(x.to(NPU)) + x.to(NPU).exp() * x.to(NPU).tanh()
        yield f"gelu_sigmoid_rsqrt_{n}", lambda: F.gelu(x.to(NPU)) * x.to(NPU).sigmoid() + (x.to(NPU).abs() + 1).rsqrt()
        yield f"div_pow_{n}", lambda: x.to(NPU) / (x.to(NPU).abs() + 0.5) + x.to(NPU).pow(2)
        yield f"sum_mean_amax_{n}", lambda: torch.cat([x.to(NPU).sum(-1), x.to(NPU).mean(-1), x.to(NPU).amax(-1)], -1)
        q, k, v = det(2, 8, 9, 64, dtype=dt, seed=7), det(2, 2, 9, 64, dtype=dt, seed=8), det(2, 2, 9, 64, dtype=dt, seed=9)
        yield f"sdpa_gqa_causal_{n}", lambda: F.scaled_dot_product_attention(q.to(NPU), k.to(NPU), v.to(NPU),
                                                                           is_causal=True, enable_gqa=True)
        emb = det(100, 32, dtype=dt, seed=10)
        idx = torch.tensor([[3, 99, 0, 41], [7, 7, 15, 64]])
        yield f"embedding_{n}", lambda: F.embedding(idx.to(NPU), emb.to(NPU))
        yield f"cumsum_{n}", lambda: x.to(NPU).float().cumsum(-1)
    xw, ww = det(5, 256, dtype=torch.bfloat16, seed=11), det(96, 256, dtype=torch.bfloat16, seed=12)

    def w4a8():
        qw, sc = torch_npu.quantize_weight_q4(ww.to(NPU))
        return torch_npu.linear_w4a8(xw.to(NPU), qw, sc, None)
    yield "w4a8_linear_bf16", w4a8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    res = {}
    with torch.no_grad():
        for name, fn in cases():
            torch_npu.reset_stats()
            out = fn()
            st, fb = torch_npu.stats(), torch_npu.fallback_stats()
            res[name] = dict(sha=digest(out), descs=st["_total"]["descs"], fallback=sorted(fb))
            print(f"{name:28s} {res[name]['sha']}  descs={res[name]['descs']:3d}  fallback={res[name]['fallback']}")
    meta = dict(machine=platform.machine(), torch=torch.__version__)
    print(meta)
    if a.json:
        json.dump(dict(meta=meta, results=res), open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
