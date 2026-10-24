import time, torch, torch_npu
a = torch.randn(128, 256); b = torch.randn(256, 96)
t = time.time(); c = (a.to("npu") @ b.to("npu")).cpu(); dt = time.time() - t
err = (c - a @ b).abs().max().item()
print(f"npu matmul 128x256x96: max|err| vs CPU = {err:.2e}  ({dt:.2f} s wall)", "PASS" if err < 1e-3 else "FAIL")
print("stats:", {k: v for k, v in torch_npu.stats().items() if k == "_total"})
