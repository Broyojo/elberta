#!/usr/bin/env python
"""Reference MTP draft chains (eval/mtp.py) for a token sequence: prints, for every
anchor t, the k greedy drafts the Qwen3.5 MTP head proposes for x_{t+2..t+k+1}."""
import argparse, os, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "eval"))
import mtp as M  # noqa
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ids", required=True)
ap.add_argument("--k", type=int, default=3)
a = ap.parse_args()
torch.set_num_threads(32)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
mt = M.QwenMTP(model, a.model)
ids = torch.tensor([int(x) for x in open(a.ids).read().split()])
g, _, hpost = M.main_forward(model, ids)
d = mt.draft_chain(hpost, ids, k=a.k)  # [k, L-1]
for t in range(d.shape[1]):
    print(t, " ".join(str(int(x)) for x in d[:, t]), "| target", int(g[t + 1]) if t + 1 < len(g) else -1)
