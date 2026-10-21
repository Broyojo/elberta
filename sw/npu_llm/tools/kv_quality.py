#!/usr/bin/env python
"""KV-cache precision vs quality: teacher-forced decode over a long reference sequence with each KV format.

The prompt is prefilled up to --split tokens and every later position is a decode step (T=1) attending to
the whole cache, so the comparison with the HF fp32 reference covers all positions after --split (long
context, where KV precision matters).

  kv_quality.py --name qwen3.5-0.8b_long --model runs/models/qwen3.5-0.8b-q4.npullm [--kv int8,int4] [--split 256]
Results -> runs/validation/kvq_<name>.json
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def sh(cmd, env):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {cmd}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="reference name under runs/ref/<name>_fp32")
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv", default="int8,int4", help="comma list of kv formats, each optionally kv@binary@label")
    ap.add_argument("--split", type=int, default=256)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--tag", default="", help="suffix of the result file (kvq_<name><tag>.json)")
    a = ap.parse_args()
    os.chdir(ROOT)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    refd = f"runs/ref/{a.name}_fp32"
    meta = json.load(open(refd + "/meta.json"))
    res = {"name": a.name, "model": os.path.basename(a.model), "split": a.split, "len": meta["len"], "runs": []}
    for item in a.kv.split(","):
        kv, binary, label = (item.split("@") + ["", ""])[:3]
        extra = []
        if kv.endswith("-norot"):  # int4 without the Hadamard rotation
            kv, extra = kv[:-len("-norot")], ["--kv-rot", "0"]
        binary = binary or "./build/npu-llm"
        label = label or kv
        out = f"runs/validation/kvq_{a.name}_{label}.f32"
        sh([binary, a.model, "--ids-file", refd + "/ids.txt", "--eval-logits", out, "--vmode", "decode",
            "--split", str(a.split), "--kv", kv, "--chunk", "64", "--ctx", str(max(4096, meta["len"] + 64)), "-q"] + extra, env)
        r = json.loads(sh([sys.executable, "tools/compare.py", refd, out, "--from", str(a.split - 1)], env))
        r["kv"] = kv
        r["label"] = label
        res["runs"].append(r)
        print(f"  {label:12s}: top1 {r['top1_agree_n']}/{r['positions']}  mean KL {r['mean_kl']:.4g}  min cos {r['min_cosine']:.5f}"
              + (f"  ppl x{r['ppl_ratio']:.4f}" if "ppl_ratio" in r else ""),
              flush=True)
        os.remove(out)
    dst = f"runs/validation/kvq_{a.name}{a.tag}.json"
    json.dump(res, open(dst, "w"), indent=1)
    print("wrote", dst)


if __name__ == "__main__":
    main()
