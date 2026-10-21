"""Collect calibration statistics (H = sum x x^T per linear input, n rows) from the fp32 model.

Calibration data: wikitext-2 *train* windows + rendered tool-use transcripts (glaive function calling + SWE-agent trajectories),
disjoint from the wikitext-2 test split used for perplexity.

  python eval/calib.py --model qwen3.5-0.8b --nwiki 24 --nagent 8 --threads 40
  -> eval/runs/cache/<model>_calib.pt  {name: {'H': [K,K] fp32, 'n': rows}}
"""
import argparse
import os
import time

import torch
import torch.nn as nn

from common import text_model, CACHE, agentic_convs, render_messages, load_model, load_tokenizer, log, needs_bos, setup_threads, wikitext_ids


def calib_sequences(tok, nwiki, nagent, seqlen=2048, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = wikitext_ids(tok, "train")
    seqs = []
    for _ in range(nwiki):
        i = int(torch.randint(0, len(ids) - seqlen - 1, (1,), generator=g))
        seqs.append(ids[i:i + seqlen])
    if nagent:
        convs = agentic_convs("glaive", 200, seed=seed + 1) + agentic_convs("swe", 40, seed=seed + 1)
        import random
        random.Random(seed).shuffle(convs)
        buf = []
        for c in convs:
            buf.extend(tok(render_messages(tok, c), add_special_tokens=False).input_ids[:4096])
            if len(buf) >= nagent * seqlen:
                break
        for k in range(nagent):
            seqs.append(torch.tensor(buf[k * seqlen:(k + 1) * seqlen]))
    if needs_bos(tok):
        seqs = [torch.cat([torch.tensor([tok.bos_token_id]), s[:-1]]) for s in seqs]
    return seqs


def collect(model, seqs, skip=("lm_head",)):
    stats = {}
    alias = {}
    seen = {}
    hooks = []

    def mk(name):
        def hook(mod, inp):
            x = inp[0].detach()
            key = (x.data_ptr(), tuple(x.shape))
            if key in seen:  # same input tensor (q/k/v, gate/up, ...); refs held => no address reuse
                alias[name] = seen[key][0]
                return
            seen[key] = (name, x)  # keeping x alive also prevents address reuse within a forward
            x = x.reshape(-1, x.shape[-1]).float()
            st = stats.get(name)
            if st is None:
                st = stats[name] = {"H": torch.zeros(x.shape[1], x.shape[1]), "n": 0}
            st["H"].addmm_(x.T, x)
            st["n"] += x.shape[0]
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not any(s in name for s in skip) and \
                not any(s in name for s in ("visual", "vision", "audio")):
            hooks.append(mod.register_forward_pre_hook(mk(name)))
    with torch.no_grad():
        for i, s in enumerate(seqs):
            seen.clear()
            t = time.time()
            text_model(model)(s[None])
            log(f"calib seq {i + 1}/{len(seqs)} {time.time() - t:.1f}s")
    for h in hooks:
        h.remove()
    for name, src in alias.items():
        if name not in stats:
            stats[name] = stats[src]  # shared tensor (saved once by torch.save)
    return stats


def collect_head(model, seqs):
    """X^T X of the lm_head input (the final-norm hidden states), for GPTQ of the output projection."""
    H, n = None, 0
    with torch.no_grad():
        for i, s in enumerate(seqs):
            h = text_model(model)(s[None]).last_hidden_state[0].float()
            H = h.T @ h if H is None else H.addmm_(h.T, h)
            n += h.shape[0]
            log(f"head calib seq {i + 1}/{len(seqs)}")
    return {"lm_head": {"H": H, "n": n}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--head", action="store_true", help="collect only the lm_head input statistics (-> <model>_calib_head.pt)")
    ap.add_argument("--nwiki", type=int, default=24)
    ap.add_argument("--nagent", type=int, default=8)
    ap.add_argument("--threads", type=int, default=40)
    a = ap.parse_args()
    setup_threads(a.threads)
    tok = load_tokenizer(a.model)
    model = load_model(a.model)
    seqs = calib_sequences(tok, a.nwiki, a.nagent)
    st = collect_head(model, seqs) if a.head else collect(model, seqs)
    out = os.path.join(CACHE, f"{a.model}_calib{'_head' if a.head else ''}.pt")
    torch.save(st, out)
    log("saved", out, len(st), "linears")
