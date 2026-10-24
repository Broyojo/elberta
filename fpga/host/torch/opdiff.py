"""Element-level view of bitexact.py's kernels, split into their single ops: prints, per op, a digest and the
output bytes (zlib + base64), so the riscv64 run on the FPGA SoC (RTL NPU) can be diffed element by element against
host emulation (functional model).  python opdiff.py > out.txt;  python opdiff.py --diff host.txt fpga.txt"""
import base64, hashlib, sys, zlib
import os
sys.path.insert(0, os.environ.get("TORCH_NPU_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sw", "torch_npu")))


def cases():
    import torch, torch.nn.functional as F, torch_npu  # noqa: F401
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from bitexact import det
    N = "npu"
    for dt in (torch.float32, torch.bfloat16):
        n = str(dt).split(".")[-1]
        x = det(4, 7, 128, dtype=dt, seed=3)
        yield f"gelu_{n}", lambda: F.gelu(x.to(N))
        yield f"sigmoid_{n}", lambda: x.to(N).sigmoid()
        yield f"abs1_{n}", lambda: x.to(N).abs() + 1
        yield f"rsqrt_{n}", lambda: (x.abs() + 1).to(N).rsqrt()
        yield f"recip_{n}", lambda: (x.abs() + 0.5).to(N).reciprocal()
        yield f"div_{n}", lambda: x.to(N) / (x.abs() + 0.5).to(N)
        yield f"pow2_{n}", lambda: x.to(N).pow(2)
        yield f"mul_{n}", lambda: x.to(N) * x.to(N)
        yield f"add_{n}", lambda: x.to(N) + x.to(N).sigmoid().cpu().to(N)
        wl, bl = det(48, 128, dtype=dt, seed=5), det(48, dtype=dt, seed=6)
        yield f"linear_nobias_{n}", lambda: F.linear(x.to(N), wl.to(N))
        yield f"linear_{n}", lambda: F.linear(x.to(N), wl.to(N), bl.to(N))
    xw, ww = det(5, 256, dtype=torch.bfloat16, seed=11), det(96, 256, dtype=torch.bfloat16, seed=12)
    yield "q4_weight", lambda: torch.cat([t.cpu().reshape(-1).view(torch.uint8) for t in torch_npu.quantize_weight_q4(ww.to(N))])
    yield "w4a8_from_cpu_q4", lambda: torch_npu.linear_w4a8(xw.to(N), *[t.cpu().to(N) for t in torch_npu.quantize_weight_q4(ww.to(N))], None)


def run():
    import torch
    with torch.no_grad():
        for name, fn in cases():
            t = fn().detach().cpu().contiguous()
            b = t.view(torch.uint8).numpy().tobytes()
            print(name, str(t.dtype).split(".")[-1], list(t.shape), hashlib.sha256(b).hexdigest()[:16],
                  base64.b64encode(zlib.compress(b, 9)).decode(), flush=True)


def load(p):
    r = {}
    for line in open(p, errors="ignore"):
        f = line.split()
        if len(f) >= 5 and f[1] in ("float32", "bfloat16", "uint8") and f[-1].isascii():
            try:
                r[f[0]] = (f[1], zlib.decompress(base64.b64decode(f[-1])))
            except Exception:
                pass
    return r


def diff(a, b):
    import numpy as np
    A, B = load(a), load(b)
    for k in A:
        if k not in B:
            print(f"{k:20s} missing"); continue
        dt, x = A[k]; y = B[k][1]
        if dt == "uint8":
            u, v = np.frombuffer(x, np.uint8), np.frombuffer(y, np.uint8)
            nd = int((u != v).sum()); print(f"{k:20s} {nd}/{u.size} bytes differ"); continue
        it = np.uint32 if dt == "float32" else np.uint16
        u, v = np.frombuffer(x, it).astype(np.int64), np.frombuffer(y, it).astype(np.int64)
        d = np.abs(u - v)  # ulp distance for same-sign values
        idx = np.nonzero(d)[0]
        f = (lambda w: np.frombuffer(w, np.float32)) if dt == "float32" else \
            (lambda w: (np.frombuffer(w, np.uint16).astype(np.uint32) << 16).view(np.float32))
        msg = f"{k:20s} {len(idx)}/{u.size} differ, max {int(d.max()) if len(idx) else 0} ulp"
        if len(idx):
            i = idx[0]; msg += f"; first [{i}] host {f(x)[i]!r} fpga {f(y)[i]!r}"
        print(msg)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--diff":
        diff(sys.argv[2], sys.argv[3])
    else:
        run()
