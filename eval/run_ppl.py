"""Wikitext-2 (raw, test) perplexity under NPU numerics configs.

  python eval/run_ppl.py --model qwen3.5-0.8b --configs fp32 w8_a8_kv8 w4-rtn_a8_kv8 --windows 64 --threads 40

Windows: the test split (documents joined with "\\n\\n") is tokenised once; non-overlapping windows of
2048 tokens (stride 2048); the first --windows windows are used for every config.  Gemma gets a BOS
prepended to each window (loss over all 2048 window tokens); Qwen has no BOS (loss over 2047).
Compute: fp32 activations everywhere (bf16 checkpoint weights upcast exactly) so that only the
emulated NPU quantisation differs between configs.  Results (incl. per-window NLL) are appended to
eval/runs/ppl_<model>.json.
"""
import argparse
import gc
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import npu_numerics as N
from common import CACHE, RUNS, load_model, load_tokenizer, log, needs_bos, parse_cfg, save_json, setup_threads, wikitext_ids


def quantize_embedding_if_tied(model, bits):
    """Tied embeddings are one table in memory: if the lm_head is stored as Q8/Q4, the embedding
    lookup reads the same quantised rows."""
    if bits is None:
        return
    emb = model.get_input_embeddings()
    if not getattr(model.config.get_text_config(), "tie_word_embeddings", False):
        return
    W = emb.weight.data
    if W.shape[1] % 32:
        return
    q, d = N.quant_w_q8(W) if bits == 8 else N.quant_w_q4_rtn(W)
    emb.weight.data = N.dequant_w(q, d).to(W.dtype)


def build(model_name, cfg_str, calib=None):
    cfg = parse_cfg(cfg_str)
    if cfg is not None and os.environ.get("NPU_SKIP"):
        cfg.skip = tuple(os.environ["NPU_SKIP"].split(","))
    if cfg_str == "bf16":
        model = load_model(model_name, dtype=torch.bfloat16, attn="sdpa")
        return model, None
    attn = "npu_kv8" if (cfg is not None and cfg.kv8) else "npu_ref"
    model = load_model(model_name, attn=attn)
    if cfg is not None:
        stats = None
        if cfg.method in ("search", "gptq") and cfg.w_bits == 4:
            stats = calib
        head_gptq = cfg.extra.get("head_gptq")
        if head_gptq:  # lm_head GPTQ: needs the head's input statistics (calib.py --head)
            stats = dict(stats or {})
            stats.update(torch.load(os.path.join(CACHE, f"{model_name}_calib_head.pt")))
        # untie lm_head from the embedding so that replacing it does not touch the embedding
        if not head_gptq:
            quantize_embedding_if_tied(model, cfg.lm_head_bits)
        else:  # tied: the embedding lookup reads the same (GPTQ-quantised) table, set after the head is quantised
            emb = model.get_input_embeddings()
            emb.weight = torch.nn.Parameter(emb.weight.data.clone(), requires_grad=False)
        qc, qpath = None, None
        if cfg.w_bits == 4 and cfg.method == "gptq":
            qpath = os.path.join(CACHE, f"gptq_{model_name}.pt")
            qc = torch.load(qpath) if os.path.exists(qpath) else {}
        N.apply_npu_numerics(model, cfg, stats, log=log, qcache=qc)
        if head_gptq and getattr(model.config.get_text_config(), "tie_word_embeddings", False):
            model.get_input_embeddings().weight.data = model.lm_head.weight.data.to(model.get_input_embeddings().weight.dtype)
        if qc is not None and qc.pop("__dirty__", False):
            torch.save(qc, qpath)
            log("saved GPTQ weights", qpath)
    return model, cfg


@torch.no_grad()
def eval_ppl(model, tok, ids, windows, seqlen=2048, log_every=8, base=None, save_base=None, topk=32):
    """Perplexity, plus (if `base` = baseline top-k cache) KL(base || config) and top-1 agreement.
    KL is computed on the baseline's top-k tokens plus one 'rest' bucket (a lower bound of the full
    KL that is tight when the top-k mass is ~1)."""
    bos = needs_bos(tok)
    nlls, counts, kls, agree = [], [], [], []
    saved = {"idx": [], "lp": []}
    t0 = time.time()
    for w in range(windows):
        x = ids[w * seqlen:(w + 1) * seqlen]
        if bos:
            x = torch.cat([torch.tensor([tok.bos_token_id]), x])
        out = model(x[None], use_cache=False)
        logits = out.logits[0, :-1].float()
        del out
        tgt = x[1:]
        lp = torch.log_softmax(logits, -1)
        del logits
        nll = -lp.gather(1, tgt[:, None]).sum().item()
        nlls.append(nll)
        counts.append(len(tgt))
        if save_base is not None:
            v, i = lp.topk(topk, dim=-1)
            saved["idx"].append(i.to(torch.int32))
            saved["lp"].append(v)
        if base is not None:
            bi = base["idx"][w].long()
            bv = base["lp"][w]
            qv = lp.gather(1, bi)
            pt = bv.exp()
            p_rest = (1 - pt.sum(-1)).clamp_min(1e-10)
            q_rest = (1 - qv.exp().sum(-1)).clamp_min(1e-10)
            kl = (pt * (bv - qv)).sum(-1) + p_rest * (p_rest.log() - q_rest.log())
            kls.append(kl.sum().item())
            agree.append((lp.argmax(-1) == bi[:, 0]).sum().item())
        del lp
        if (w + 1) % log_every == 0 or w == windows - 1:
            ppl = math.exp(sum(nlls) / sum(counts))
            extra = f" kld={sum(kls) / sum(counts):.5f} top1={sum(agree) / sum(counts):.4f}" if kls else ""
            log(f"  window {w + 1}/{windows} ppl={ppl:.4f}{extra} ({(time.time() - t0) / (w + 1):.1f}s/window)")
    if save_base is not None:
        torch.save(saved, save_base)
    return math.exp(sum(nlls) / sum(counts)), nlls, counts, kls, agree


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--seqlen", type=int, default=2048, help="window length; != 2048 suffixes the result keys _s<len>")
    ap.add_argument("--threads", type=int, default=40)
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--data", default="wikitext", choices=["wikitext", "chat"])
    ap.add_argument("--base-from", default=None, help="compute KLD against another model's fp32 run (e.g. QAT vs original)")
    a = ap.parse_args()
    setup_threads(a.threads)
    dsuf = ("" if a.data == "wikitext" else "_" + a.data) + ("" if a.seqlen == 2048 else f"_s{a.seqlen}")
    out = a.out or os.path.join(RUNS, f"ppl{dsuf}_{a.model}.json")
    import json
    res = json.load(open(out)) if os.path.exists(out) else {}
    tok = load_tokenizer(a.model)
    from common import chat_ids
    ids = wikitext_ids(tok, "test") if a.data == "wikitext" else chat_ids(tok)
    nwin = min(a.windows, len(ids) // a.seqlen)
    log(f"{a.model}: {a.data} {len(ids)} tokens, using {nwin} windows")
    calib = None
    for c in a.configs:
        base_model = a.base_from or a.model
        has_base = os.path.exists(os.path.join(CACHE, f"base_top32{dsuf}_{base_model}_{nwin}.pt"))
        if c in res and not a.force and res[c].get("windows") == nwin and (("kld" in res[c]) or (c == "fp32" and has_base)):
            log(f"skip {c} (done: ppl={res[c]['ppl']:.4f})")
            continue
        cfg = parse_cfg(c)
        if cfg is not None and cfg.w_bits == 4 and cfg.method in ("search", "gptq") and calib is None and not (
                cfg.method == "gptq" and os.path.exists(os.path.join(CACHE, f"gptq_{a.model}.pt"))):
            p = os.path.join(CACHE, f"{a.model}_calib.pt")
            log("loading calibration stats", p)
            calib = torch.load(p)
        t = time.time()
        model, cfg = build(a.model, c, calib)
        tq = time.time() - t
        base_path = os.path.join(CACHE, f"base_top32{dsuf}_{base_model}_{nwin}.pt")
        is_base = c == "fp32" and not a.base_from
        base = torch.load(base_path) if (not is_base and os.path.exists(base_path)) else None
        ppl, nlls, counts, kls, agree = eval_ppl(model, tok, ids, nwin, seqlen=a.seqlen, base=base,
                                                 save_base=base_path if is_base else None)
        res[c] = {"ppl": ppl, "windows": nwin, "tokens": sum(counts), "nll": nlls, "counts": counts,
                  "quant_time_s": tq, "eval_time_s": time.time() - t - tq, "threads": a.threads}
        if kls:
            res[c].update({"kld": sum(kls) / sum(counts), "top1_agree": sum(agree) / sum(counts),
                           "kl_win": kls, "agree_win": agree})
        log(f"== {a.model} {c}: ppl={ppl:.4f}" + (f" kld={res[c]['kld']:.5f} top1={res[c]['top1_agree']:.4f}" if kls else ""))
        res = {**(json.load(open(out)) if os.path.exists(out) else {}), c: res[c]}
        save_json(res, out)
        del model
        gc.collect()
