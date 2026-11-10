"""Decode throughput of a commercial GPU with vLLM, for checking model/compare.py against a measurement.

  python vllm_bench.py MODEL PROMPTS.txt OUT.json [--spec-tokens K] [--batches 1,2,4,8,16,32] [--max-tokens 256]

For each batch size B, B real agent prompts (chat template, greedy) are answered together with up to --max-tokens
tokens each. A one-token pass first measures prefill, so decode tokens/s = generated tokens / (total time - prefill
time). With --spec-tokens K the model's own MTP head drafts K tokens per step (vLLM "mtp" method) and the accepted
tokens per step are read from vLLM's metrics."""
import argparse
import json
import time

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--spec-tokens", type=int, default=0)
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()
    batches = [int(b) for b in a.batches.split(",")]
    prompts = [l.strip() for l in open(a.prompts) if l.strip()]
    kw = dict(model=a.model, max_model_len=4096, max_num_seqs=max(batches), gpu_memory_utilization=0.88,
              enable_prefix_caching=False)
    if a.spec_tokens:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.spec_tokens}
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for p in prompts]
    llm.generate(chats[:2], SamplingParams(max_tokens=16, temperature=0))  # warm-up
    rows = []
    for B in batches:
        ps = chats[:B]
        t0 = time.perf_counter()
        llm.generate(ps, SamplingParams(max_tokens=1, temperature=0))
        t_pre = time.perf_counter() - t0
        sp = SamplingParams(max_tokens=a.max_tokens, temperature=0, ignore_eos=True)
        t0 = time.perf_counter()
        wall0 = time.time()
        outs = llm.generate(ps, sp)
        t_all = time.perf_counter() - t0
        wall1 = time.time()
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        t_dec = max(1e-6, t_all - t_pre)
        rows.append(dict(B=B, tokens=n, seconds=round(t_all, 3), prefill_s=round(t_pre, 3), wall=[wall0, wall1],
                         tps_total=round(n / t_dec, 1), tps_per_agent=round(n / t_dec / B, 1)))
        print(rows[-1], flush=True)
    acc = None
    try:
        m = {x.name: x for x in llm.get_metrics()}
        dr = m.get("vllm:spec_decode_num_drafts"); ac = m.get("vllm:spec_decode_num_accepted_tokens")
        if dr and ac and dr.value:
            acc = 1 + ac.value / dr.value  # tokens per step = 1 bonus + accepted drafts
    except Exception as e:
        print("no spec metrics:", e)
    json.dump(dict(model=a.model, spec_tokens=a.spec_tokens, tokens_per_step=acc, rows=rows), open(a.out, "w"), indent=1)
    print("tokens per step", acc)


if __name__ == "__main__":
    main()
