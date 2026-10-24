#!/usr/bin/env python3
"""Pull the npu-llm stats JSON blocks (one per run: greedy, mtp) out of FPGA Linux console logs.
   extract_runs.py <out.json> <log> [...]      the log name's model tag (…_q<tag>.log) labels the runs"""
import json, re, sys

def blocks(text):
    # each run prints its --json file with `cat` after the run: a top-level {...} spanning several lines
    out, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0: start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try: out.append(json.loads(text[start:i + 1]))
                except json.JSONDecodeError: pass
    return [b for b in out if "outputs" in b]

res = []
for f in sys.argv[2:]:
    t = open(f, errors="replace").read().replace("\r", "")
    tag = re.search(r"_q([0-9.]+b)", f).group(1)
    for mode, b in zip(("greedy", "mtp"), blocks(t)):
        dec_steps = b["steps"]
        res.append({"model": f"qwen3.5-{tag}-q4", "mode": mode, "prompt_tokens": b["prompt_tokens"],
                    "gen_tokens": b["gen_tokens"], "steps": dec_steps, "prefill_s": b["prefill_s"],
                    "decode_s": b["decode_s"], "outputs": b["outputs"][0], "text": b["texts"][0]})
json.dump(res, open(sys.argv[1], "w"), indent=1)
for r in res:
    print(f'{r["model"]:16s} {r["mode"]:6s} prefill {r["prefill_s"]:7.2f} s  decode {r["decode_s"]:7.2f} s  steps {r["steps"]}  {r["text"][:60]!r}')
