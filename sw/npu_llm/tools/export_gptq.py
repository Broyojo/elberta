#!/usr/bin/env python3
"""Export an eval GPTQ cache (eval/runs/cache/gptq_<model>.pt: {hf linear name:
(q int8 [N,K], d fp16 [N,K/32])}) to safetensors for `npu-llm-convert --q4-gptq`.

  export_gptq.py ../../eval/runs/cache/gptq_qwen3.5-9b.pt runs/models/qwen3.5-9b.gptq.safetensors
"""
import sys

import torch
from safetensors.torch import save_file


def main():
    src, dst = sys.argv[1], sys.argv[2]
    c = torch.load(src, map_location="cpu")
    out = {}
    for k, v in c.items():
        if k.startswith("__") or not isinstance(v, (tuple, list)) or len(v) != 2:
            continue
        q, d = v
        assert q.dtype == torch.int8 and d.dtype == torch.float16, k
        assert q.shape[1] == d.shape[1] * 32 and q.shape[0] == d.shape[0], k
        assert int(q.min()) >= -8 and int(q.max()) <= 7, k
        out[k + ".q"] = q.contiguous()
        out[k + ".d"] = d.contiguous()
    save_file(out, dst)
    n = sum(t.numel() for k, t in out.items() if k.endswith(".q"))
    print(f"{len(out) // 2} linears, {n / 1e6:.1f} M params -> {dst}")


if __name__ == "__main__":
    main()
