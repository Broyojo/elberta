#!/usr/bin/env python
"""Speculative-decoding benchmark: run npu-llm on a prompt set with greedy, MTP (k=1..4)
and n-gram drafting; aggregate acceptance, tokens/step and descriptors/step.
Output: runs/bench/<name>.json"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def run(model, prompt, args, n, threads):
    out = "runs/bench/tmp.json"
    cmd = ["./build/npu-llm", model, "--prompt", prompt, "--chat", "-n", str(n), "--json", out, "-q"] + args
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    if r.returncode:
        print(r.stderr[-2000:]); raise SystemExit("failed")
    return json.load(open(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--ks", default="1,2,3,4")
    ap.add_argument("--ngram-k", type=int, default=4)
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--dv", type=int, default=0, help="also run MTP k=3 with this draft vocabulary")
    ap.add_argument("--max-prompts", type=int, default=8)
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs("runs/bench", exist_ok=True)
    prompts = [l.strip() for l in open("tools/data/spec_prompts.txt") if l.strip()][:a.max_prompts]
    configs = [("greedy", [])]
    if not a.no_mtp:
        configs += [(f"mtp_k{k}", ["--spec", "mtp", "--k", k]) for k in a.ks.split(",")]
    if a.dv and not a.no_mtp:
        configs += [(f"mtp_k3_dv{a.dv // 1024}k", ["--spec", "mtp", "--k", "3", "--draft-vocab", str(a.dv)])]
    configs += [(f"ngram_k{a.ngram_k}", ["--spec", "ngram", "--k", str(a.ngram_k)])]
    res = {"name": a.name, "model": a.model, "n": a.n, "prompts": prompts, "configs": {}}
    ref = {}
    for cname, args in configs:
        agg = {"gen_tokens": 0, "steps": 0, "descs": 0, "execs": 0, "draft_tokens": 0, "accepted": 0, "decode_s": 0.0,
               "accept_hist": None, "identical_to_greedy": 0}
        for i, p in enumerate(prompts):
            j = run(a.model, p, args, a.n, a.threads)
            for k in ("gen_tokens", "steps", "descs", "execs", "draft_tokens", "accepted", "decode_s"):
                agg[k] += j[k]
            h = j.get("accept_hist") or []
            if h:
                agg["accept_hist"] = [x + y for x, y in zip(agg["accept_hist"], h)] if agg["accept_hist"] else h
            if cname == "greedy":
                ref[i] = j["outputs"][0]
                agg.setdefault("texts", []).append(j.get("texts", [""])[0])
            agg["identical_to_greedy"] += int(j["outputs"][0] == ref.get(i))
            print(cname, i, j["gen_tokens"], j["steps"], flush=True)
        dec = agg["gen_tokens"] - len(prompts)  # first token of each prompt comes from prefill
        agg["tokens_per_step"] = dec / max(1, agg["steps"])
        agg["descs_per_step"] = agg["descs"] / max(1, agg["steps"])
        agg["execs_per_step"] = agg["execs"] / max(1, agg["steps"])
        agg["acceptance"] = agg["accepted"] / max(1, agg["draft_tokens"])
        res["configs"][cname] = agg
        print(cname, json.dumps({k: v for k, v in agg.items() if k != "texts"}), flush=True)
        json.dump(res, open(f"runs/bench/{a.name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
