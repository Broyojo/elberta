"""Greedy GSM8K accuracy (first N test problems, chat template, short CoT) for a numerics config.

  python eval/gsm8k.py --model qwen3.5-4b --config fp32 --n 200
Qwen3.5 is run with enable_thinking=False (short visible CoT instead of a long thinking trace).
"""
import argparse
import os
import re
import time

import torch

from common import RUNS, load_tokenizer, log, save_json, setup_threads
from spec_accept import build_model, generate

INSTR = ("Solve the following math problem. Reason step by step, briefly, and finish with a line of the "
         "form '#### <number>'.\n\n")


def extract(txt):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", txt)
    if not m:
        m = re.findall(r"(-?[\d,]*\.?\d+)", txt)
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="fp32")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=40)
    a = ap.parse_args()
    setup_threads(a.threads)
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").select(range(a.n))
    tok = load_tokenizer(a.model)
    kw = {"enable_thinking": False} if "qwen" in a.model else {}
    prompts = []
    for i, r in enumerate(ds):
        txt = tok.apply_chat_template([{"role": "user", "content": INSTR + r["question"]}], tokenize=False,
                                      add_generation_prompt=True, **kw)
        prompts.append({"domain": "gsm8k", "i": i, "prompt": tok(txt, add_special_tokens=False).input_ids})
    model, cfg = build_model(a.model, a.config)
    t = time.time()
    outs = generate(model, tok, prompts, max_new=a.max_new, bs=a.bs)
    outs.sort(key=lambda o: o["i"])
    correct = 0
    recs = []
    for o in outs:
        r = ds[o["i"]]
        gold = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        txt = tok.decode(o["gen"], skip_special_tokens=True)
        pred = extract(txt)
        ok = pred is not None and abs(pred - gold) < 1e-6
        correct += ok
        recs.append({"i": o["i"], "gold": gold, "pred": pred, "ok": bool(ok), "gen_tokens": len(o["gen"]), "text": txt,
                     "prompt": o["prompt"], "gen": o["gen"]})
    res = {"model": a.model, "config": a.config, "n": len(outs), "accuracy": correct / len(outs),
           "time_s": time.time() - t, "records": recs}
    save_json(res, os.path.join(RUNS, f"gsm8k_{a.model}_{a.config}.json"))
    log(f"== GSM8K {a.model} {a.config}: {correct}/{len(outs)} = {correct / len(outs):.3f}")
