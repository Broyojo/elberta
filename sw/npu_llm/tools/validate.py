#!/usr/bin/env python
"""Validation matrix for one model: HF references + npu-llm runs + comparisons.

  validate.py --name qwen3.5-0.8b --repo Qwen/Qwen3.5-0.8B --exact runs/models/x-bf16.npullm \
              --quant runs/models/x-q4.npullm [--prompt ...] [--n-gen 24]

References (tools/ref_hf.py): HF fp32 greedy generation + teacher-forced logits, and
HF + eval/npu_numerics fake-quant (W4A8 KV8, lm_head Q8) teacher-forced on the same ids.
Engine runs (teacher-forced on the same ids, --split = prompt length):
  exact weights (bf16 storage of the bf16 checkpoint = HF fp32 math) with f32 / bf16 / int8 KV,
  in prefill, decode (T=1) and verify (T=k+1) modes; quantised weights with int8 KV (and int4 KV with --kv4).
Results -> runs/validation/<name>.json
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PY = sys.executable


def sh(cmd, env=None):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {cmd}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--exact", required=True, help=".npullm with bf16/f32 weights")
    ap.add_argument("--quant", default=None, help=".npullm with q4 weights")
    ap.add_argument("--quant-cfg", default="w4-rtn_a8_kv8_lm8")
    ap.add_argument("--prompt", default="The history of the transistor begins in")
    ap.add_argument("--n-gen", type=int, default=24)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--threads", type=int, default=60)
    ap.add_argument("--skip-ref", action="store_true")
    ap.add_argument("--prompt-file", default=None, help="long prompt (exercises sliding windows / long KV)")
    ap.add_argument("--tag", default="", help="suffix for result / reference names")
    ap.add_argument("--quick", action="store_true", help="only exact-kvf32 prefill+decode and quant decode")
    ap.add_argument("--kv4", action="store_true", help="also run the quantised weights with an int4 KV cache")
    ap.add_argument("--runs", default=None, help="comma list of run labels to (re)run; merged into the existing JSON")
    a = ap.parse_args()
    os.chdir(ROOT)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), HF_HUB_OFFLINE="1")
    refd = f"runs/ref/{a.name}{a.tag}_fp32"
    qrefd = f"runs/ref/{a.name}{a.tag}_{a.quant_cfg}"
    if not a.skip_ref or not os.path.exists(refd + "/meta.json"):
        pa = ["--prompt-file", a.prompt_file] if a.prompt_file else ["--prompt", a.prompt]
        sh([PY, "tools/ref_hf.py", "--model", a.repo] + pa + ["--n-gen", str(a.n_gen), "--out", refd,
            "--threads", str(min(a.threads, 48))], env)
        if a.quant:
            sh([PY, "tools/ref_hf.py", "--model", a.repo, "--ids", refd + "/ids.txt", "--n-gen", "0",
                "--npu-cfg", a.quant_cfg, "--out", qrefd, "--threads", str(min(a.threads, 48))], env)
    meta = json.load(open(refd + "/meta.json"))
    P = meta["prompt_len"]
    ids = refd + "/ids.txt"
    os.makedirs("runs/validation", exist_ok=True)
    res = {"name": a.name, "repo": a.repo, "prompt": meta.get("prompt_text"), "ref_gen_text": meta["text"],
           "prompt_len": P, "len": meta["len"], "runs": []}

    only = set(a.runs.split(",")) if a.runs else None
    outj = f"runs/validation/{a.name}{a.tag}.json"
    if only and os.path.exists(outj):
        old = json.load(open(outj))
        res["runs"] = [r for r in old["runs"] if r["run"] not in only]

    def run(model, kv, vmode, refs, label):
        if only and label not in only:
            return
        out = f"runs/validation/{a.name}{a.tag}_{label}.f32"
        sh(["./build/npu-llm", model, "--ids-file", ids, "--eval-logits", out, "--vmode", vmode, "--split", str(P),
            "--k", str(a.k), "--kv", kv, "--chunk", "64", "--ctx", str(max(4096, meta["len"] + 64)), "-q"], env)
        for rname, rdir in refs:
            if not os.path.exists(rdir + "/meta.json"):
                continue
            r = json.loads(sh([PY, "tools/compare.py", rdir, out, "--from", str(P - 1)]))
            r.update({"run": label, "weights": os.path.basename(model), "kv": kv, "vmode": vmode, "ref": rname})
            res["runs"].append(r)
            print(f"  {label:28s} vs {rname:10s}: top1 {r['top1_agree_n']}/{r['positions']}  max|d| {r['max_abs_diff']:.4g} (gen {r['max_abs_diff_after_first']:.4g})"
                  f"  min cos {r['min_cosine']:.6f}  KL {r['mean_kl']:.3g}", flush=True)
        os.remove(out)

    for vmode in (("prefill",) if a.quick else ("prefill", "decode", "verify")):
        run(a.exact, "f32", vmode, [("hf_fp32", refd)], f"exact_kvf32_{vmode}")
    if not a.quick:
        run(a.exact, "bf16", "decode", [("hf_fp32", refd)], "exact_kvbf16_decode")
        run(a.exact, "int8", "decode", [("hf_fp32", refd)], "exact_kv8_decode")
    if a.quant:
        for vmode in (("decode",) if a.quick else ("prefill", "decode", "verify")):
            run(a.quant, "int8", vmode, [("hf_fp32", refd), ("hf_fakequant", qrefd)], f"w4a8_kv8_{vmode}")
            if a.kv4:
                run(a.quant, "int4", vmode, [("hf_fp32", refd), ("hf_fakequant", qrefd)], f"w4a8_kv4_{vmode}")
    json.dump(res, open(f"runs/validation/{a.name}{a.tag}.json", "w"), indent=1)
    print("wrote", f"runs/validation/{a.name}{a.tag}.json")


if __name__ == "__main__":
    main()
