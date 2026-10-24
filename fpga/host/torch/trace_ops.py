"""Descriptor traces (NPU_TRACE_DESCS=1, stderr) of single torch_npu ops on bitexact.py inputs, for comparing what
host emulation and the FPGA SoC execute.  python trace_ops.py [abs1|linear_bf16|w4a8]..."""
import os, sys
sys.path.insert(0, os.environ.get("TORCH_NPU_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "sw", "torch_npu")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F, torch_npu  # noqa: E402
from bitexact import det  # noqa: E402

N = "npu"
x = det(4, 7, 128, dtype=torch.float32, seed=3)
xb = x.to(torch.bfloat16)
ops = {
    "abs1": lambda: (x.to(N).abs(), "abs"),
    "abs1_add": None,
    "linear_bf16": lambda: F.linear(xb.to(N), det(48, 128, dtype=torch.bfloat16, seed=5).to(N), det(48, dtype=torch.bfloat16, seed=6).to(N)),
}
with torch.no_grad():
    for name in sys.argv[1:] or ["abs1", "linear_bf16"]:
        if name == "abs1":
            a = x.to(N).abs()
            print(f"--- {name}: add", file=sys.stderr, flush=True)
            r = a + 1
        elif name == "linear_bf16":
            w, b, xi = det(48, 128, dtype=torch.bfloat16, seed=5).to(N), det(48, dtype=torch.bfloat16, seed=6).to(N), xb.to(N)
            print(f"--- {name}", file=sys.stderr, flush=True)
            r = F.linear(xi, w, b)
        print(name, r.cpu().float().reshape(-1)[:4].tolist(), r.cpu().float().reshape(-1)[-4:].tolist(), flush=True)
