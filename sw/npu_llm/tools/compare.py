#!/usr/bin/env python
"""Compare npu-llm teacher-forced logits with a reference (tools/ref_hf.py output).

  compare.py <ref_dir> <engine_logits.f32> [--from P] [--json out.json]
Reports, over positions P..L-1 (default: the generated region):
  top-1 agreement, max |logit diff|, mean |diff|, min cosine, and the reference
  top-1/top-2 margin at disagreements (ties within noise are not errors).
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("eng")
    ap.add_argument("--from", dest="frm", type=int, default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.ref, "meta.json")))
    V, L = meta["vocab"], meta["len"]
    R = np.fromfile(os.path.join(a.ref, "logits.f32"), dtype=np.float32).reshape(L, V)
    E = np.fromfile(a.eng, dtype=np.float32)
    Ve = E.size // L
    E = E.reshape(L, Ve)
    if Ve != V:  # padded vocab in HF
        n = min(V, Ve)
        R, E = R[:, :n], E[:, :n]
    p0 = meta["prompt_len"] - 1 if a.frm is None else a.frm
    R, E = R[p0:], E[p0:]
    tr, te = R.argmax(-1), E.argmax(-1)
    agree = float((tr == te).mean())
    d = np.abs(R - E)
    cos = (R * E).sum(-1) / (np.linalg.norm(R, axis=-1) * np.linalg.norm(E, axis=-1) + 1e-30)
    srt = np.sort(R, axis=-1)
    margin = srt[:, -1] - srt[:, -2]
    dis = np.nonzero(tr != te)[0]
    # KL(ref || eng)
    lr = R - R.max(-1, keepdims=True); lr = lr - np.log(np.exp(lr).sum(-1, keepdims=True))
    le = E - E.max(-1, keepdims=True); le = le - np.log(np.exp(le).sum(-1, keepdims=True))
    kl = (np.exp(lr) * (lr - le)).sum(-1)
    # teacher-forced NLL of the next reference token (perplexity ratio vs the reference)
    nll = {}
    idf = os.path.join(a.ref, "ids.txt")
    if os.path.exists(idf):
        ids = np.array([int(x) for x in open(idf).read().replace(",", " ").split()])
        nxt = ids[p0 + 1:p0 + 1 + len(lr)]
        n = len(nxt)
        if n:
            nr, ne = -lr[np.arange(n), nxt].mean(), -le[np.arange(n), nxt].mean()
            nll = {"nll_ref": float(nr), "nll_eng": float(ne), "ppl_ratio": float(np.exp(ne - nr)), "nll_positions": n}
    res = {
        "label": a.label, "positions": int(len(tr)), "top1_agree": agree, "top1_agree_n": int((tr == te).sum()),
        "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
        "max_abs_diff_after_first": float(d[1:].max()) if len(d) > 1 else 0.0,
        "rel_max_diff": float(d.max() / (np.abs(R).max() + 1e-30)),
        "min_cosine": float(cos.min()), "mean_kl": float(kl.mean()), "max_kl": float(kl.max()),
        "disagree_ref_margins": [float(margin[i]) for i in dis],
        **nll,
    }
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
