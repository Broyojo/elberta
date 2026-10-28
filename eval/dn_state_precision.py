#!/usr/bin/env python
"""Gated DeltaNet state precision: the recurrent state stored as fp32 / bf16 / fp16 / 8-bit (INT8 or FP8 E4M3 with a
scale per state row, or plain FP8) between tokens.

The NPU decodes a DeltaNet layer by reading the state, computing in fp32 and writing it back (model/hw.py: the state is
3x its bytes of DRAM traffic per step), so storing it in 16 bits halves the largest per-sequence traffic of a batched
Qwen3.5 decode step.  This runs the HF model in fp32 with the gated delta rule replaced by the token-by-token
recurrence, the state rounded to the storage format after every token (as decode would store it), and compares the
teacher-forced logits with the fp32 reference (sw/npu_llm/tools/ref_hf.py: chunked rule, fp32 state).

  dn_state_precision.py --repo Qwen/Qwen3.5-0.8B --ref <runs/ref/<name>_long_fp32> [--formats f32,bf16,f16]
    [--from 256] [--json out.json]
"""
import argparse
import json
import os
import time

import numpy as np
import torch

FMT = {"f32": None, "bf16": torch.bfloat16, "f16": torch.float16, "i8r": "i8r", "f8r": "f8r", "f8": torch.float8_e4m3fn}


def store_state(S, store):
    """S [B, H, Dk, Dv] rounded to the storage format.  i8r / f8r: one fp16 scale per state row (per head and k
    index, over the Dv values: 2 bytes per 128), INT8 symmetric / FP8 E4M3 scaled to its range"""
    if store is None:
        return S
    if store in ("i8r", "f8r"):
        amax = S.abs().amax(-1, keepdim=True).clamp_min(1e-30)
        top = 127.0 if store == "i8r" else 448.0
        sc = (amax / top).to(torch.float16).to(torch.float32).clamp_min(1e-30)
        x = S / sc
        x = x.round().clamp(-127, 127) if store == "i8r" else x.to(torch.float8_e4m3fn).to(torch.float32)
        return x * sc
    return S.to(store).to(torch.float32)


def make_rule(store):
    def rule(query, key, value, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
             **kwargs):
        dt = query.dtype
        query, key, value, beta, g = [x.transpose(1, 2).to(torch.float32).contiguous() for x in (query, key, value, beta, g)]
        if use_qk_l2norm_in_kernel:
            query = query * torch.rsqrt((query * query).sum(-1, keepdim=True) + 1e-6)
            key = key * torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
        query = query / (query.shape[-1] ** 0.5)
        B, H, L, Dk = key.shape
        Dv = value.shape[-1]
        S = torch.zeros(B, H, Dk, Dv) if initial_state is None else initial_state.to(torch.float32)
        out = torch.zeros_like(value)
        for i in range(L):
            q, k, v = query[:, :, i], key[:, :, i], value[:, :, i]
            S = S * g[:, :, i].exp()[..., None, None]
            d = (v - (S * k.unsqueeze(-1)).sum(-2)) * beta[:, :, i].unsqueeze(-1)
            S = S + k.unsqueeze(-1) * d.unsqueeze(-2)
            out[:, :, i] = (S * q.unsqueeze(-1)).sum(-2)
            S = store_state(S, store)  # written back in the storage format, read back for the next token
        return out.transpose(1, 2).contiguous().to(dt), (S if output_final_state else None)
    return rule


def metrics(R, E, ids, p0):
    R, E = R[p0:], E[p0:]
    lr = R - R.max(-1, keepdims=True); lr = lr - np.log(np.exp(lr).sum(-1, keepdims=True))
    le = E - E.max(-1, keepdims=True); le = le - np.log(np.exp(le).sum(-1, keepdims=True))
    kl = (np.exp(lr) * (lr - le)).sum(-1)
    nxt = ids[p0 + 1:p0 + 1 + len(lr) - 1]
    n = len(nxt)
    nr, ne = -lr[np.arange(n), nxt].mean(), -le[np.arange(n), nxt].mean()
    return dict(positions=int(len(R)), top1_agree=float((R.argmax(-1) == E.argmax(-1)).mean()), mean_kl=float(kl.mean()),
                max_kl=float(kl.max()), ppl_ratio=float(np.exp(ne - nr)),
                mean_kl_last_quarter=float(kl[3 * len(kl) // 4:].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--formats", default="f32,bf16,f16")
    ap.add_argument("--from", dest="frm", type=int, default=256)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq
    meta = json.load(open(os.path.join(a.ref, "meta.json")))
    V, L = meta["vocab"], meta["len"]
    ids = np.array([int(x) for x in open(os.path.join(a.ref, "ids.txt")).read().replace(",", " ").split()])[:L]
    R = np.fromfile(os.path.join(a.ref, "logits.f32"), dtype=np.float32).reshape(L, V)
    model = AutoModelForCausalLM.from_pretrained(a.repo, dtype=torch.float32)
    model.eval()
    res = dict(repo=a.repo, ref=os.path.basename(a.ref.rstrip("/")), len=int(L), from_pos=a.frm, runs={})
    for f in a.formats.split(","):
        mq.torch_chunk_gated_delta_rule = make_rule(FMT[f])
        t0 = time.time()
        with torch.no_grad():
            E = model(torch.tensor(ids[None]), use_cache=False).logits[0].float().numpy()
        n = min(V, E.shape[-1])
        r = metrics(R[:, :n], E[:, :n], ids, a.frm)
        r["seconds"] = round(time.time() - t0, 1)
        res["runs"][f] = r
        print(f, json.dumps(r), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
