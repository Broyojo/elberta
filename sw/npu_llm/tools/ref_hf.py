#!/usr/bin/env python
"""Hugging Face reference for npu-llm validation.

Greedy-generates --n-gen tokens with transformers (fp32 by default), then runs
one teacher-forced forward over prompt+generation and stores
  <out>/ids.txt          prompt+generated token ids (space separated)
  <out>/meta.json        prompt length, generated ids, text, dtype
  <out>/logits.f32       float32 [L, V] logits of every position
Optionally (--npu-cfg w4_a8_kv8 etc.) the eval/ fake-quant NPU numerics are applied
(eval/npu_numerics.py), so the engine's quantised path can be compared with an
independent PyTorch emulation of the same arithmetic.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The history of the transistor begins")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--ids", default=None, help="use these token ids (space separated file) instead of a prompt")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--npu-cfg", default=None, help="eval/ NPU fake-quant config, e.g. w4-rtn_a8_kv8_lm8")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--attn", default="eager", help="HF attention implementation for the plain reference")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    dt = getattr(torch, a.dtype)
    t0 = time.time()
    attn = a.attn
    if a.npu_cfg:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "eval"))
        import npu_numerics as N  # noqa
        N.register_npu_attention()
        attn = "npu_kv8" if "kv8" in a.npu_cfg else "npu_ref"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, attn_implementation=attn).eval()
    if a.npu_cfg:
        from common import parse_cfg  # eval/common.py
        cfg = parse_cfg(a.npu_cfg)
        N.apply_npu_numerics(model, cfg, None, log=lambda *x: None)
    print(f"loaded {a.model} in {time.time() - t0:.0f}s", flush=True)
    if a.ids:
        ids = [int(x) for x in open(a.ids).read().split()]
        plen = len(ids)
    else:
        text = open(a.prompt_file).read() if a.prompt_file else a.prompt
        if a.chat:
            text = tok.apply_chat_template([{"role": "user", "content": a.prompt}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False).input_ids
        if "gemma" in a.model.lower() and tok.bos_token_id is not None and ids[0] != tok.bos_token_id:
            ids = [tok.bos_token_id] + ids
        plen = len(ids)
    x = torch.tensor([ids])
    with torch.no_grad():
        if a.n_gen > 0:
            out = model.generate(x, max_new_tokens=a.n_gen, do_sample=False, min_new_tokens=a.n_gen)
            full = out[0].tolist()
        else:
            full = ids
        logits = model(torch.tensor([full]), use_cache=False).logits[0].float().numpy()
    gen = full[plen:]
    open(os.path.join(a.out, "ids.txt"), "w").write(" ".join(map(str, full)))
    logits.astype(np.float32).tofile(os.path.join(a.out, "logits.f32"))
    json.dump({"model": a.model, "prompt_len": plen, "gen": gen, "text": tok.decode(gen), "dtype": a.dtype,
               "npu_cfg": a.npu_cfg, "vocab": int(logits.shape[1]), "len": len(full),
               "prompt_text": tok.decode(ids)},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("prompt:", tok.decode(ids))
    print("gen:", tok.decode(gen))


if __name__ == "__main__":
    main()
