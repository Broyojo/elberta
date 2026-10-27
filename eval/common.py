"""Shared helpers: model loading, datasets, NPU config parsing."""
from __future__ import annotations

import json
import os
import re
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import npu_numerics as N  # noqa: E402

RUNS = os.path.join(HERE, "runs")
CACHE = os.path.join(RUNS, "cache")
os.makedirs(CACHE, exist_ok=True)

MODELS = {
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "gemma4-12b": "google/gemma-4-12B-it",
    "gemma4-12b-qat": "google/gemma-4-12B-it-qat-q4_0-unquantized",
    "gemma4-e4b": "google/gemma-4-E4B-it",
    "gemma4-e4b-qat": "google/gemma-4-E4B-it-qat-q4_0-unquantized",
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def setup_threads(n):
    torch.set_num_threads(n)
    os.environ.setdefault("OMP_NUM_THREADS", str(n))


def parse_cfg(s: str) -> N.NPUConfig | None:
    """'fp32' | 'bf16' | e.g. 'w4-gptq_a8_kv8_lm8', 'w8_a8_kv8', 'w16_a8_kv8', 'w4-rtn_a16_kv16'."""
    if s in ("fp32", "bf16"):
        return None
    m = re.fullmatch(r"w(4|8|16)(?:-(rtn|search|gptq|qat))?(-mix)?_a(8|16)_kv(4r|4t|4|8|16)(?:_lm(4|8|16)(g)?)?", s)
    if not m:
        raise ValueError(f"bad config {s}")
    wb, meth, mix, ab, kvb, lmb, lmg = m.groups()
    wb = None if wb == "16" else int(wb)
    lm = 8 if lmb is None else (None if lmb == "16" else int(lmb))
    if wb is None and lmb is None:
        lm = None
    # kv4: K Q4_0 per token, V Q4_0 per channel per 32-token block; kv4t: V Q4_0 per token (npu_numerics _KV_BITS);
    # kv4r: npu-llm --kv int4 (Hadamard-rotated q / k / v, symmetric int4 K per 32 and V per token)
    N._KV_BITS = 4 if kvb.startswith("4") else 8
    N._V4 = "tok" if kvb == "4t" else "chan32"
    N._KV_ROT = kvb == "4r"
    return N.NPUConfig(w_bits=wb, a8=(ab == "8"), kv8=(kvb != "16"), method=meth or "rtn",
                       lm_head_bits=lm, lm_head_a8=(ab == "8" and lm is not None),
                       extra={**({"mix": True} if mix else {}), **({"head_gptq": True} if lmg else {})})


def load_model(name_or_path: str, dtype=torch.float32, attn="npu_ref"):
    from transformers import AutoModelForCausalLM
    N.register_npu_attention()
    path = MODELS.get(name_or_path, name_or_path)
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=attn)
    model.eval()
    log(f"loaded {path} as {type(model).__name__} in {time.time() - t:.0f}s, attn={attn}")
    return model


def text_model(model):
    """The decoder stack (module with .layers / .norm / .rotary_emb) of a CausalLM or multimodal LM."""
    m = model.model
    return getattr(m, "language_model", m)


def load_tokenizer(name_or_path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODELS.get(name_or_path, name_or_path))


def needs_bos(tok):
    return tok.bos_token_id is not None and "gemma" in tok.name_or_path.lower()


def wikitext_ids(tok, split="test"):
    key = re.sub(r"[^A-Za-z0-9]", "_", tok.name_or_path) + f"_wt2_{split}.pt"
    p = os.path.join(CACHE, key)
    if os.path.exists(p):
        return torch.load(p)
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"])
    ids = torch.tensor(tok(text, add_special_tokens=False).input_ids, dtype=torch.long)
    torch.save(ids, p)
    return ids


def agentic_convs(source="glaive", n=200, seed=0):
    """Tool-use transcripts as lists of {role, content} (roles system/user/assistant/tool).
    glaive: glaiveai/glaive-function-calling-v2 conversations that contain function responses
            (assistant tool call -> tool JSON result -> assistant answer that quotes the result).
    swe:    nebius/SWE-agent-trajectories (coding agent; tool observations = file views, command
            output; given as user turns in the original data, kept as role 'tool' here)."""
    p = os.path.join(CACHE, f"agentic_{source}_{n}_{seed}.json")
    if os.path.exists(p):
        return json.load(open(p))
    import random
    from datasets import load_dataset
    out = []
    rnd = random.Random(seed)
    if source == "glaive":
        ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
        idx = list(range(len(ds)))
        rnd.shuffle(idx)
        for i in idx:
            r = ds[i]
            if "FUNCTION RESPONSE" not in r["chat"]:
                continue
            msgs = [{"role": "system", "content": r["system"].replace("SYSTEM: ", "", 1).strip()}]
            parts = re.split(r"\n*(USER|ASSISTANT|FUNCTION RESPONSE): ", r["chat"])
            role_map = {"USER": "user", "ASSISTANT": "assistant", "FUNCTION RESPONSE": "tool"}
            for k in range(1, len(parts) - 1, 2):
                txt = parts[k + 1].replace("<|endoftext|>", "").strip()
                msgs.append({"role": role_map[parts[k]], "content": txt})
            if len(msgs) >= 4:
                out.append(msgs)
            if len(out) >= n:
                break
    elif source == "swe":
        ds = load_dataset("nebius/SWE-agent-trajectories", split="train", streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=2000)
        for r in ds:
            tr = r["trajectory"]
            msgs = []
            for k, m in enumerate(tr):
                role = {"system": "system", "ai": "assistant", "user": "user"}[m["role"]]
                if role == "user" and k > 1:
                    role = "tool"
                msgs.append({"role": role, "content": m.get("text") or m.get("system_prompt") or ""})
            out.append(msgs)
            if len(out) >= n:
                break
    else:
        raise ValueError(source)
    save_json(out, p)
    return out


def render_messages(tok, msgs, add_generation_prompt=False):
    """Chat-template rendering; 'tool' turns fall back to user turns if the template rejects them."""
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       enable_thinking=False)
    except Exception:
        m2 = [{"role": "user" if m["role"] == "tool" else m["role"],
               "content": ("Tool output:\n" + m["content"]) if m["role"] == "tool" else m["content"]} for m in msgs]
        # merge consecutive same-role turns (some templates require alternation)
        merged = []
        for m in m2:
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1]["content"] += "\n\n" + m["content"]
            else:
                merged.append(dict(m))
        return tok.apply_chat_template(merged, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       enable_thinking=False)


def chat_ids(tok, n_glaive=300, n_swe=40, seed=11):
    """In-distribution text for instruction-tuned models: rendered tool-use conversations (glaive
    function calling + SWE-agent trajectories, seed disjoint from calibration), concatenated."""
    key = re.sub(r"[^A-Za-z0-9]", "_", tok.name_or_path) + f"_chat_{n_glaive}_{n_swe}_{seed}.pt"
    p = os.path.join(CACHE, key)
    if os.path.exists(p):
        return torch.load(p)
    convs = agentic_convs("glaive", n_glaive, seed=seed) + agentic_convs("swe", n_swe, seed=seed)
    import random
    random.Random(seed).shuffle(convs)
    out = []
    for c in convs:
        ids = tok(render_messages(tok, c), add_special_tokens=False).input_ids[:6144]
        if ids and ids[0] == tok.bos_token_id:
            ids = ids[1:]
        out.extend(ids)
    ids = torch.tensor(out, dtype=torch.long)
    torch.save(ids, p)
    return ids


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
