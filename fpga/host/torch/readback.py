"""Where do the wrong elements of x.abs() + 1 (FPGA SoC, PyTorch) come from?  Compares the NPU result with the
CPU result through several readback paths, with the descriptors traced (NPU_TRACE_DESCS=1)."""
import os, sys, time
sys.path.insert(0, os.environ.get("TORCH_NPU_DIR", "/opt/torch_npu"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch_npu  # noqa: E402
from bitexact import det  # noqa: E402

N = "npu"


def bad(t, ref):
    d = (t.float() != ref.float()).reshape(-1).nonzero()
    return f"{d.numel()}/{ref.numel()} wrong" + (f", first {d[0].item()}" if d.numel() else "")


with torch.no_grad():
    for dt in (torch.float32, torch.bfloat16):
        x = det(4, 7, 128, dtype=dt, seed=3)
        ref = x.abs() + 1
        print(f"--- {dt}: a = x.to(N).abs(); r = a + 1", file=sys.stderr, flush=True)
        a = x.to(N).abs()
        r = a + 1
        print(f"--- {dt}: r.cpu() #1", file=sys.stderr, flush=True)
        c1 = r.cpu()
        print(f"--- {dt}: r.cpu() #2", file=sys.stderr, flush=True)
        c2 = r.cpu()
        del a
        time.sleep(1)
        c3 = r.cpu()
        s = (r.sum().cpu().item(), ref.float().sum().item())
        print(f"{dt}: copy1 {bad(c1, ref)}; copy2 {bad(c2, ref)}; copy3 (after free + 1 s) {bad(c3, ref)}; "
              f"npu sum {s[0]} cpu sum {s[1]}", flush=True)
        # the same op chain with the result kept on the NPU side until a second NPU op reads it
        r2 = x.to(N).abs() + 1
        z = (r2 * 1).cpu()
        print(f"{dt}: (abs + 1) * 1 {bad(z, ref)}", flush=True)
