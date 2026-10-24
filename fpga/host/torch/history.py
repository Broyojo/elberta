"""Does x.abs() + 1 go wrong on the FPGA SoC only after other ops ran in the process?  Runs opdiff.py's op order
(gelu, sigmoid, then abs + 1) and variants, checking every result against the CPU, descriptors traced."""
import os, sys
sys.path.insert(0, os.environ.get("TORCH_NPU_DIR", "/opt/torch_npu"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F, torch_npu  # noqa: E402
from bitexact import det  # noqa: E402

N = "npu"
x = det(4, 7, 128, dtype=torch.float32, seed=3)


def chk(name, t, ref):
    d = (t.cpu().float() != ref.float()).reshape(-1).nonzero()
    print(f"{name:28s} {d.numel()}/{ref.numel()} wrong" + (f", first {d[0].item()}" if d.numel() else ""), flush=True)


ops = {"gelu": (lambda: F.gelu(x.to(N)), None), "sigmoid": (lambda: x.to(N).sigmoid(), None),
       "abs1": (lambda: x.to(N).abs() + 1, x.abs() + 1), "rsqrt": (lambda: (x.abs() + 1).to(N).rsqrt(), None)}
with torch.no_grad():
    for seq in (["abs1"], ["gelu", "abs1"], ["sigmoid", "abs1"], ["gelu", "sigmoid", "abs1"], ["abs1", "abs1"],
                ["gelu", "sigmoid", "abs1", "abs1"], ["rsqrt", "abs1"]):
        print(f"--- {seq}", file=sys.stderr, flush=True)
        for i, o in enumerate(seq):
            f, ref = ops[o]
            r = f()
            if ref is not None:
                chk(f"{'+'.join(seq)}[{i}]", r, ref)
