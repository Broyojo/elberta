"""Check which tensors of a Gemma QAT q4_0 'unquantized' checkpoint lie on the Q4_0 grid."""
import collections
import json
import sys

import torch

import npu_numerics as N
from common import RUNS, load_model, save_json, setup_threads

setup_threads(16)
name = sys.argv[1]
m = load_model(name)
agg = collections.defaultdict(list)
for n, mm in m.named_modules():
    if not isinstance(mm, torch.nn.Linear) or any(s in n for s in ("vision", "audio")):
        continue
    W = mm.weight.data
    if W.shape[1] % 32:
        print("K not multiple of 32:", n, tuple(W.shape))
        continue
    exact, mx, mean = N.is_q4_representable(W, tol=0.0)
    near, _, _ = N.is_q4_representable(W, tol=1e-2)
    key = n.split(".")[-1] if "layers" in n else n
    agg[key].append((exact, near, mx, mean, W.numel()))
E = m.get_input_embeddings().weight.data
ex, mx, mean = N.is_q4_representable(E, tol=0.0)
nr, _, _ = N.is_q4_representable(E, tol=1e-2)
agg["embed_tokens"].append((ex, nr, mx, mean, E.numel()))
out = {}
for k, v in agg.items():
    w = sum(x[4] for x in v)
    out[k] = {"tensors": len(v), "frac_blocks_exact": sum(x[0] * x[4] for x in v) / w,
              "frac_blocks_within_1pct": sum(x[1] * x[4] for x in v) / w,
              "max_rel_err": max(x[2] for x in v), "mean_rel_err": sum(x[3] * x[4] for x in v) / w}
    print(k, out[k], flush=True)
save_json(out, f"{RUNS}/qat_grid_{name}.json")
