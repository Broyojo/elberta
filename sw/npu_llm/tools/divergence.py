#!/usr/bin/env python
"""Where a speculative run's output differs from plain greedy decoding, measure the
greedy-path top-2 logit margin at the first divergent position (teacher-forced decode
logits of the plain path).  Small margins = numerical near-ties between the verify
(chunked) and decode (per-token) execution paths."""
import json, os, subprocess, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
bench, model, cfg = sys.argv[1], sys.argv[2], sys.argv[3]
spec_args = sys.argv[4:]
d = json.load(open(bench))
env = dict(os.environ)
out = []
for i, p in enumerate(d["prompts"]):
    def gen(extra):
        subprocess.run([os.environ.get("NPU_LLM_BIN", "./build/npu-llm"), model, "--prompt", p, "--chat", "-n", str(d["n"]), "--json", "runs/div.json", "-q"] + extra,
                       check=True, capture_output=True, env=env)
        j = json.load(open("runs/div.json"))
        return j["prompt_ids"][0], j["outputs"][0]
    ids, g = gen([])
    _, s = gen(spec_args)
    if g == s:
        out.append({"prompt": i, "identical": True}); continue
    k = next(t for t in range(min(len(g), len(s))) if g[t] != s[t])
    seq = ids + g[:k + 1]
    open("runs/div_ids.txt", "w").write(" ".join(map(str, seq)))
    subprocess.run([os.environ.get("NPU_LLM_BIN", "./build/npu-llm"), model, "--ids-file", "runs/div_ids.txt", "--eval-logits", "runs/div.f32", "--vmode", "decode",
                    "--split", str(len(ids)), "-q"], check=True, capture_output=True, env=env)
    L = np.fromfile("runs/div.f32", dtype=np.float32).reshape(len(seq), -1)[len(ids) + k - 1]
    srt = np.sort(L)
    out.append({"prompt": i, "identical": False, "first_diff": k, "greedy_tok": g[k], "spec_tok": s[k],
                "logit_greedy": float(L[g[k]]), "logit_spec": float(L[s[k]]), "top2_margin": float(srt[-1] - srt[-2])})
    print(out[-1], flush=True)
json.dump(out, open(f"runs/bench/divergence_{cfg}.json", "w"), indent=1)
