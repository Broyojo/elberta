"""Speculative-decoding acceptance measurements.

  gen:  greedy continuations of the main model (per numerics config) on three prompt domains
        (wikitext prose, glaive function-calling answers after tool results, SWE-agent coding-agent
        turns after tool observations).  Teacher forcing the model on its *own* greedy output
        reproduces greedy speculative decoding exactly: the verifier's greedy token at every
        position equals the next token of the sequence, so chained acceptance is well defined.
  eval: on those sequences (generated region only):
        * Qwen3.5 native MTP head: alpha_1 and chained drafts k = 1..4 (expected accepted tokens
          and tokens per verification step from a step-by-step greedy spec-decode simulation),
        * prompt-lookup (n-gram) drafting, k = 1..8,
        and alpha_1 of the MTP head teacher-forced on natural text (wikitext test windows and
        original agentic transcripts, assistant tokens only; target = main model's greedy token).

  python eval/spec_accept.py gen  --model qwen3.5-0.8b --config fp32
  python eval/spec_accept.py eval --model qwen3.5-0.8b --config fp32 [--gen-config fp32]
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

import npu_numerics as N
from common import (CACHE, MODELS, RUNS, agentic_convs, load_model, load_tokenizer, log, needs_bos, parse_cfg,
                    render_messages, save_json, setup_threads, wikitext_ids)


# ------------------------------------------------------------------------------------- prompts --
def build_prompts(tok, n_sum=12, n_math=12, n_glaive=40, n_swe=16, seed=7, max_prompt=3000):
    """Chat prompts in four domains: 'sum' (summarise a wikitext-2 test passage), 'math' (GSM8K *train*
    questions, short CoT), 'glaive' (answer after a function result), 'swe' (coding-agent turn after a
    tool observation).  Qwen3.5 thinking mode is disabled (enable_thinking=False)."""
    rnd = random.Random(seed)
    P = []
    ids = wikitext_ids(tok, "test")
    for i in range(n_sum):
        o = rnd.randrange(0, len(ids) - 600)
        passage = tok.decode(ids[o:o + 384])
        msgs = [{"role": "user", "content": "Here is an excerpt from an encyclopedia article:\n\n" + passage
                 + "\n\nWrite a detailed summary of this excerpt, keeping the key names, numbers and dates."}]
        P.append({"domain": "sum", "prompt": tok(render_messages(tok, msgs, True), add_special_tokens=False).input_ids})
    from datasets import load_dataset
    gs = load_dataset("openai/gsm8k", "main", split="train")
    for i in rnd.sample(range(len(gs)), n_math):
        msgs = [{"role": "user", "content": "Solve the following math problem. Reason step by step, briefly, and "
                 "finish with a line of the form '#### <number>'.\n\n" + gs[i]["question"]}]
        P.append({"domain": "math", "prompt": tok(render_messages(tok, msgs, True), add_special_tokens=False).input_ids})
    for c in agentic_convs("glaive", 300, seed=seed):
        cut = [i for i in range(1, len(c)) if c[i]["role"] == "assistant" and c[i - 1]["role"] == "tool"]
        if not cut:
            continue
        i = cut[-1]
        txt = render_messages(tok, c[:i], add_generation_prompt=True)
        P.append({"domain": "glaive", "prompt": tok(txt, add_special_tokens=False).input_ids,
                  "reference": c[i]["content"]})
        if sum(p["domain"] == "glaive" for p in P) >= n_glaive:
            break
    for c in agentic_convs("swe", 60, seed=seed):
        cut = [i for i in range(4, len(c)) if c[i]["role"] == "assistant" and c[i - 1]["role"] == "tool"]
        if not cut:
            continue
        i = rnd.choice(cut)
        # keep system + task + as many recent turns as fit
        for keep in range(min(i - 2, 12), 0, -1):
            msgs = c[:2] + c[i - keep:i]
            if msgs[2]["role"] == "tool":  # keep alternation sensible
                msgs = c[:2] + c[i - keep - 1:i] if i - keep - 1 >= 2 else msgs
            txt = render_messages(tok, msgs, add_generation_prompt=True)
            t = tok(txt, add_special_tokens=False).input_ids
            if len(t) <= max_prompt:
                break
        if len(t) > max_prompt:
            continue
        P.append({"domain": "swe", "prompt": t})
        if sum(p["domain"] == "swe" for p in P) >= n_swe:
            break
    return P


@torch.no_grad()
def generate(model, tok, prompts, max_new=256, bs=8):
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    eos = model.generation_config.eos_token_id
    eos = list(eos) if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
    for t in ("<|im_end|>", "<end_of_turn>", "<turn|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id and i not in eos:
            eos.append(i)
    out = []
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]["prompt"]))
    for b0 in range(0, len(order), bs):
        idx = order[b0:b0 + bs]
        L = max(len(prompts[i]["prompt"]) for i in idx)
        inp = torch.full((len(idx), L), pad, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            p = prompts[i]["prompt"]
            inp[r, L - len(p):] = torch.tensor(p)
            att[r, L - len(p):] = 1
        t = time.time()
        g = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=pad, eos_token_id=eos)
        for r, i in enumerate(idx):
            gen = g[r, L:].tolist()
            # cut after first eos
            for j, x in enumerate(gen):
                if x in eos:
                    gen = gen[:j + 1]
                    break
            out.append({**prompts[i], "gen": gen})
        log(f"  gen batch {b0 // bs + 1}: {len(idx)} x (prompt<={L}) in {time.time() - t:.0f}s")
    return out


# ------------------------------------------------------------------------------------- n-gram --
def ngram_draft(ctx, k, nmax=4, nmin=2):
    """Prompt lookup: most recent earlier occurrence of the longest matching suffix n-gram
    (ctx: 1-D int numpy array)."""
    L = len(ctx)
    for n in range(nmax, nmin - 1, -1):
        if L <= n:
            continue
        m = np.ones(L - n, bool)  # candidate starts j < L-n
        for i in range(n):
            m &= ctx[i:L - n + i] == ctx[L - n + i]
        hits = np.nonzero(m)[0]
        if len(hits):
            j = hits[-1]
            return ctx[j + n:j + n + k].tolist()
    return []


def simulate_ngram(seq, start, end, k, nmax=4, nmin=2):
    """Greedy spec decoding over seq[start:end] (the generated tokens; seq[start] is produced by the
    prefill).  Returns (#verify steps, #tokens emitted, #drafted, #accepted)."""
    seq = np.asarray(seq)
    pos = start + 1  # next token to produce is seq[pos]; context = seq[:pos]
    steps = toks = drafted = acc = 0
    while pos < end:
        d = ngram_draft(seq[:pos], k, nmax, nmin)
        d = d[:max(0, end - pos - 1)]
        a = 0
        while a < len(d) and d[a] == seq[pos + a]:
            a += 1
        steps += 1
        drafted += len(d)
        acc += a
        toks += a + 1
        pos += a + 1
    return steps, toks, drafted, acc


def simulate_chain(acc_mat, start, end, k):
    """acc_mat[j][t] = draft j+1 from anchor t is correct (bool, already chained-agnostic).
    Anchor t drafts tokens t+2..t+1+k; the token t+1 is the verifier's.  First anchor = start-1."""
    t = start - 1
    steps = toks = acc = 0
    while t + 2 < end:
        a = 0
        while a < k and t + 2 + a < end and acc_mat[a][t]:
            a += 1
        steps += 1
        acc += a
        toks += a + 1
        t += a + 1
    return steps, toks, acc


# --------------------------------------------------------------------------------------- main --
def build_model(model_name, cfg_str):
    from run_ppl import build
    calib = None
    cfg = parse_cfg(cfg_str)
    gq = os.path.join(CACHE, f"gptq_{model_name}.pt")
    if cfg is not None and cfg.w_bits == 4 and cfg.method in ("search", "gptq") and not (cfg.method == "gptq" and os.path.exists(gq)):
        calib = torch.load(os.path.join(CACHE, f"{model_name}_calib.pt"))
    model, cfg = build(model_name, cfg_str, calib)
    del calib
    return model, cfg


def cmd_gen(a):
    tok = load_tokenizer(a.model)
    model, cfg = build_model(a.model, a.config)
    P = build_prompts(tok)
    log(f"{len(P)} prompts: " + ", ".join(f"{d}={sum(p['domain'] == d for p in P)}" for d in ("sum", "math", "glaive", "swe")))
    out = generate(model, tok, P, max_new=a.max_new, bs=a.bs)
    save_json(out, os.path.join(RUNS, f"selfgen_{a.model}_{a.config}.json"))
    for x in out[:3] + out[-2:]:
        log(x["domain"], repr(tok.decode(x["gen"]))[:300])


def assistant_mask(tok, msgs):
    """Token ids of the rendered conversation and a mask of assistant-content tokens."""
    full = tok(render_messages(tok, msgs), add_special_tokens=False).input_ids
    mask = np.zeros(len(full), bool)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        a = len(tok(render_messages(tok, msgs[:i], add_generation_prompt=True), add_special_tokens=False).input_ids)
        b = len(tok(render_messages(tok, msgs[:i + 1]), add_special_tokens=False).input_ids)
        mask[a:min(b, len(full))] = True
    return full, mask


def cmd_eval(a):
    import mtp as M
    is_qwen = "qwen" in a.model
    out = os.path.join(RUNS, f"spec_{a.model}_{a.config}" + (f"_gen-{a.gen_config}" if a.gen_config else "")
                       + ("_hpre" if (not is_qwen and a.gemma_hidden == "pre") else "")
                       + (f"_w{a.mtp_window}" if a.mtp_window else "") + ".json")
    if os.path.exists(out) and not a.force:
        log("exists, skipping:", out)
        return
    tok = load_tokenizer(a.model)
    model, cfg = build_model(a.model, a.config)
    is_qwen = "qwen" in a.model
    mt = None
    if a.no_draft_model:
        pass
    elif is_qwen:
        mt = M.QwenMTP(model, MODELS[a.model])
        mt.quantize(cfg)
        mt.window = a.mtp_window

        def run(ids, k):
            g, _, hpost = M.main_forward(model, ids)
            return g, mt.draft_chain(hpost, ids, k=k)
    else:
        from gemma_drafter import GemmaDrafter
        mt = GemmaDrafter(model, a.model, hidden_source=a.gemma_hidden)
        mt.quantize(cfg)

        def run(ids, k):
            dr, g = mt.draft_chain(ids, k=k)
            return g, dr
    res = {"model": a.model, "config": a.config, "gen_config": a.gen_config or a.config,
           "draft_model": None if mt is None else ("qwen_mtp" if is_qwen else "gemma_assistant:" + a.gemma_hidden)}
    K = 4

    # ---- self-generated sequences: MTP chains + n-gram ----
    seqs = json.load(open(os.path.join(RUNS, f"selfgen_{a.model}_{a.gen_config or a.config}.json")))
    if a.max_seqs:
        seqs = seqs[:a.max_seqs]
    per_dom = {}
    for si, s in enumerate(seqs):
        seq = s["prompt"] + s["gen"]
        start, end = len(s["prompt"]), len(seq)
        if end - start < 4:
            continue
        d = per_dom.setdefault(s["domain"], {"n": 0, "gen_tokens": 0, "consistent": 0, "a1_hits": 0, "a1_n": 0,
                                            "depth_hits": [0] * K, "depth_n": [0] * K,
                                            "chain": {k: [0, 0, 0] for k in range(1, K + 1)},
                                            "ngram": {k: [0, 0, 0, 0] for k in (1, 2, 3, 4, 5, 6, 8)}})
        d["n"] += 1
        d["gen_tokens"] += end - start
        for k in d["ngram"]:
            r = simulate_ngram(seq, start, end, k)
            d["ngram"][k] = [x + y for x, y in zip(d["ngram"][k], r)]
        if mt is None:
            continue
        ids = torch.tensor(seq)
        g, dr = run(ids, K)
        tgt = ids[1:]
        reg = slice(start - 1, end - 1)  # positions whose next token is generated
        d["consistent"] += int((g[reg] == tgt[reg]).sum())
        # dr: [K, L-1], draft j (0-based) at anchor t predicts x_{t+2+j}
        L1 = dr.shape[1]
        # correctness vs the actual (self-generated) continuation
        acc = []
        for j in range(K):
            ok = torch.zeros(L1, dtype=torch.bool)
            n = L1 - (j + 1)
            ok[:n] = dr[j, :n] == ids[2 + j:2 + j + n]
            acc.append(ok.numpy())
        # alpha_1 over anchors t with t+2 inside generated region
        t0, t1 = start - 1, end - 2
        d["a1_hits"] += int(acc[0][t0:t1].sum())
        d["a1_n"] += t1 - t0
        chain_ok = np.ones(L1, bool)
        for j in range(K):
            tt1 = end - 2 - j
            if tt1 <= t0:
                break
            prev = chain_ok[t0:tt1]
            d["depth_n"][j] += int(prev.sum())
            d["depth_hits"][j] += int((prev & acc[j][t0:tt1]).sum())
            chain_ok = chain_ok & acc[j]
        for k in range(1, K + 1):
            r = simulate_chain(acc, start, end, k)
            d["chain"][k] = [x + y for x, y in zip(d["chain"][k], r)]
        if si % 8 == 0:
            log(f"  seq {si + 1}/{len(seqs)} {s['domain']} a1={acc[0][t0:t1].mean():.3f}")
    summ = {}
    for dom, d in per_dom.items():
        o = {"sequences": d["n"], "gen_tokens": d["gen_tokens"]}
        if mt is not None:
            o["verifier_consistency"] = d["consistent"] / max(1, d["gen_tokens"])
            o["mtp_alpha1"] = d["a1_hits"] / max(1, d["a1_n"])
            o["mtp_cond_accept_by_depth"] = [h / max(1, n) for h, n in zip(d["depth_hits"], d["depth_n"])]
            o["mtp_tokens_per_step"] = {k: v[1] / max(1, v[0]) for k, v in d["chain"].items()}
            o["mtp_accepted_per_step"] = {k: v[2] / max(1, v[0]) for k, v in d["chain"].items()}
        o["ngram_tokens_per_step"] = {k: v[1] / max(1, v[0]) for k, v in d["ngram"].items()}
        o["ngram_draft_acceptance"] = {k: v[3] / max(1, v[2]) for k, v in d["ngram"].items()}
        o["ngram_raw"] = d["ngram"]
        if mt is not None:
            o["mtp_raw"] = {"chain": d["chain"], "depth_hits": d["depth_hits"], "depth_n": d["depth_n"]}
        summ[dom] = o
    res["selfgen"] = summ

    # ---- natural text teacher forcing: alpha_1 of MTP vs main greedy ----
    if mt is not None and not a.skip_natural:
        nat = {}
        ids_all = wikitext_ids(tok, "test")
        hits = n = 0
        for w in range(a.nat_windows):
            ids = ids_all[w * 2048:(w + 1) * 2048]
            g, dr = run(ids, 1)
            Lm = len(ids) - 2
            hits += int((dr[0, :Lm] == g[1:Lm + 1]).sum())
            n += Lm
        nat["wiki"] = {"alpha1": hits / n, "positions": n}
        for src, cnt in (("glaive", a.nat_glaive), ("swe", a.nat_swe)):
            hits = n = 0
            for c in agentic_convs(src, 300 if src == "glaive" else 60, seed=11)[:cnt]:
                ids, mask = assistant_mask(tok, c)
                ids = ids[:4096]
                mask = mask[:4096]
                ids = torch.tensor(ids)
                g, dr = run(ids, 1)
                Lm = len(ids) - 2
                ok = (dr[0, :Lm] == g[1:Lm + 1]).numpy()
                m = mask[2:Lm + 2]  # drafted token x_{t+2} is assistant content
                hits += int(ok[m].sum())
                n += int(m.sum())
            nat[src] = {"alpha1": hits / max(1, n), "positions": n}
        res["natural_teacher_forced"] = nat
    save_json(res, out)
    log(json.dumps({k: v for k, v in res.items() if k != "selfgen"}, indent=None))
    for dom, o in res["selfgen"].items():
        log(dom, {k: v for k, v in o.items() if not k.endswith("raw")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "eval"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="fp32")
    ap.add_argument("--gen-config", default=None)
    ap.add_argument("--threads", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--nat-windows", type=int, default=8)
    ap.add_argument("--nat-glaive", type=int, default=40)
    ap.add_argument("--nat-swe", type=int, default=8)
    ap.add_argument("--skip-natural", action="store_true")
    ap.add_argument("--no-draft-model", action="store_true")
    ap.add_argument("--gemma-hidden", default="post", choices=["pre", "post"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--mtp-window", type=int, default=0, help="MTP drafting attends to the last W positions only")
    a = ap.parse_args()
    setup_threads(a.threads)
    {"gen": cmd_gen, "eval": cmd_eval}[a.cmd](a)
