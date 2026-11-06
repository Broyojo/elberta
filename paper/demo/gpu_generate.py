"""Text for the project page's streaming demo, generated on a GPU.

  python paper/demo/gpu_generate.py PROMPTS.txt OUT.json [--model Qwen/Qwen3.5-9B]

Each prompt is answered by Qwen3.5-9B with greedy decoding until the model ends its turn (end-of-sequence); the
token limit is only a safety net. The tokens are cut into per-token text pieces, and every answer is split into
verify steps by drawing each step's accepted-draft count from the acceptance histograms npu-llm measured for the
chip's MTP speculative decoding (the same counts it prints as "accept histogram"). OUT.json has the format
paper/demo_data.py reads: [{"B", "k", "steps": [[tokens per sequence] per step], "prompts", "pieces"}, ...]
for the 32-agent run (k = 3) and the one-agent run (k = 5)."""
import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# npu-llm, Qwen3.5-9B, chat prompts: verify steps that accepted 0, 1, ..., k drafts
ACCEPT_HIST = {3: [312, 332, 299, 609], 5: [10, 9, 11, 7, 5, 18]}


def pieces(tok, ids):
    """Text each token adds, by incremental decoding (keeps multi-byte characters whole)."""
    out, prev = [], ""
    for i in range(len(ids)):
        s = tok.decode(ids[: i + 1], skip_special_tokens=True)
        if s.endswith("�"):  # incomplete UTF-8: the next token completes it
            out.append("")
            continue
        out.append(s[len(prev):])
        prev = s
    return out


def steps_for(lengths, k, rng):
    """Split answers of the given lengths into verify steps: the first token comes from prefill, then each step
    gives 1 + accepted drafts, drawn from the measured histogram."""
    hist = ACCEPT_HIST[k]
    left = [max(0, n - 1) for n in lengths]
    steps = []
    while any(left):
        s = [min(l, 1 + rng.choices(range(k + 1), weights=hist)[0]) if l else 0 for l in left]
        left = [l - g for l, g in zip(left, s)]
        steps.append(s)
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    prompts = [l.rstrip("\n") for l in open(a.prompts) if l.strip()]
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    answers = []
    for i, p in enumerate(prompts):
        msgs = [{"role": "user", "content": p}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
        t0 = time.time()
        with torch.no_grad():
            g = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=a.max_new, do_sample=False)
        new = g[0, ids.shape[1]:].tolist()
        hit_eos = bool(new) and new[-1] in set(tok.all_special_ids)
        if hit_eos:
            new = new[:-1]
        answers.append(new)
        print(f"{i + 1:2d}/{len(prompts)} {len(new):5d} tok {'eos' if hit_eos else 'LIMIT'} {time.time() - t0:5.1f}s  {p[:50]}",
              flush=True)
    rng = random.Random(a.seed)
    runs = [dict(B=len(prompts), k=3, steps=steps_for([len(x) for x in answers], 3, rng), prompts=prompts,
                 pieces=[pieces(tok, x) for x in answers]),
            dict(B=1, k=5, steps=steps_for([len(answers[0])], 5, rng), prompts=prompts[:1],
                 pieces=[pieces(tok, answers[0])])]
    json.dump(runs, open(a.out, "w"), ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
