"""Collect eval/runs/*.json into eval/reports/*.json and print markdown tables.

  python eval/make_report.py            (run on the server, or locally after copying runs/)
"""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
REP = os.path.join(HERE, "reports")

ORDER = ["bf16", "fp32", "w16_a8_kv16", "w16_a16_kv8", "w16_a8_kv8", "w8_a16_kv16", "w8_a8_kv8",
         "w4-rtn_a16_kv16", "w4-rtn_a8_kv8", "w4-search_a16_kv16", "w4-search_a8_kv8",
         "w4-gptq_a16_kv16", "w4-gptq_a8_kv16", "w4-gptq_a8_kv8", "w4-gptq_a8_kv8_lm4", "w4-gptq_a8_kv8_lm16",
         "w4-qat_a16_kv16_lm4", "w4-qat_a8_kv8_lm4", "w4-qat_a8_kv8"]

DESC = {
    "bf16": "bf16 weights + bf16 compute (HF sdpa) -- reference only",
    "fp32": "bf16 checkpoint weights, fp32 compute (baseline)",
    "w16_a8_kv16": "A8 only (bf16 weights)",
    "w16_a16_kv8": "KV8+P8 only",
    "w16_a8_kv8": "A8 + KV8 (bf16 weights)",
    "w8_a16_kv16": "W8 (Q8_0) only",
    "w8_a8_kv8": "W8A8 KV8 (Q8_0 upper bound)",
    "w4-rtn_a16_kv16": "W4 RTN (Q4_0) only",
    "w4-rtn_a8_kv8": "W4 RTN A8 KV8",
    "w4-search_a16_kv16": "W4 imatrix scale search only",
    "w4-search_a8_kv8": "W4 imatrix scale search A8 KV8",
    "w4-gptq_a16_kv16": "W4 GPTQ only",
    "w4-gptq_a8_kv16": "W4 GPTQ A8 (KV16)",
    "w4-gptq_a8_kv8": "W4 GPTQ A8 KV8",
    "w4-gptq_a8_kv8_lm4": "W4 GPTQ A8 KV8, lm_head/embedding Q4 (RTN)",
    "w4-gptq_a8_kv8_lm16": "W4 GPTQ A8 KV8, lm_head/embedding bf16",
    "w4-qat_a16_kv16_lm4": "QAT ckpt on the Q4_0 grid (all linears + tied embedding/lm_head Q4)",
    "w4-qat_a8_kv8_lm4": "QAT ckpt Q4 everywhere + A8 KV8",
    "w4-qat_a8_kv8": "QAT ckpt Q4 linears, lm_head/embedding Q8, A8 KV8",
}


def paired(base, c):
    """Delta log-ppl (per token) with a window-paired standard error."""
    nb, cb = base["nll"], base["counts"]
    nc = c["nll"]
    d = [(x - y) / n for x, y, n in zip(nc, nb, cb)]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    return m, sd / math.sqrt(len(d))


def ppl_tables():
    out = {}
    md = []
    for f in sorted(glob.glob(os.path.join(RUNS, "ppl_*.json"))):
        model = os.path.basename(f)[4:-5]
        if model.startswith("test"):
            continue
        r = json.load(open(f))
        out[model] = {k: {kk: vv for kk, vv in v.items() if kk not in ("kl_win", "agree_win")} for k, v in r.items()}
        base = r.get("fp32")
        keys = [k for k in ORDER if k in r] + sorted(k for k in r if k not in ORDER)
        md.append(f"\n#### {model}  ({base['tokens'] if base else '?'} scored tokens, {base['windows'] if base else '?'} x 2048 windows)\n")
        md.append("| config | description | ppl | Δppl vs fp32 | ±2SE (paired) | KLD vs fp32 (nats/tok) | top-1 agree |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        for k in keys:
            v = r[k]
            if base and k != "fp32" and v.get("windows") == base.get("windows"):
                m, se = paired(base, v)
                dl = f"{100 * (math.exp(m) - 1):+.2f}%"
                s2 = f"±{200 * se:.2f}%"
            else:
                dl, s2 = "--", ""
            kl = f"{v['kld']:.4f}" if "kld" in v else "--"
            t1 = f"{100 * v['top1_agree']:.2f}%" if "top1_agree" in v else "--"
            md.append(f"| `{k}` | {DESC.get(k, '')} | {v['ppl']:.4f} | {dl} | {s2} | {kl} | {t1} |")
    return out, "\n".join(md)


def spec_tables():
    out = {}
    md = []
    for f in sorted(glob.glob(os.path.join(RUNS, "spec_*.json"))):
        r = json.load(open(f))
        key = os.path.basename(f)[5:-5]
        out[key] = r
        md.append(f"\n#### {key}  (draft model: {r.get('draft_model')})\n")
        if "natural_teacher_forced" in r:
            nat = r["natural_teacher_forced"]
            md.append("Natural-text teacher-forced alpha_1: " + ", ".join(f"{d}={v['alpha1']:.3f} (n={v['positions']})" for d, v in nat.items()))
            md.append("")
        md.append("| domain | seqs | gen tok | verifier consist. | alpha_1 | cond. accept d1..d4 | tok/step k=1 | k=2 | k=3 | k=4 | n-gram tok/step k=2 | k=4 | k=8 | n-gram draft acc (k=4) |")
        md.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for dom, o in r["selfgen"].items():
            tps = o.get("mtp_tokens_per_step", {})
            ng = o["ngram_tokens_per_step"]
            cond = o.get("mtp_cond_accept_by_depth")
            g = lambda d, k: d.get(str(k), d.get(k)) if d else None  # noqa
            fmt = lambda x: "--" if x is None else f"{x:.3f}"  # noqa
            md.append(f"| {dom} | {o['sequences']} | {o['gen_tokens']} | {fmt(o.get('verifier_consistency'))} | "
                      f"{fmt(o.get('mtp_alpha1'))} | {' / '.join(f'{c:.2f}' for c in cond) if cond else '--'} | "
                      f"{fmt(g(tps, 1))} | {fmt(g(tps, 2))} | {fmt(g(tps, 3))} | {fmt(g(tps, 4))} | "
                      f"{fmt(g(ng, 2))} | {fmt(g(ng, 4))} | {fmt(g(ng, 8))} | {fmt(g(o['ngram_draft_acceptance'], 4))} |")
    return out, "\n".join(md)


def gsm_tables():
    out = {}
    md = ["| model | config | accuracy | n |", "|---|---|---:|---:|"]
    for f in sorted(glob.glob(os.path.join(RUNS, "gsm8k_*.json"))):
        r = json.load(open(f))
        out[f"{r['model']}_{r['config']}"] = {k: v for k, v in r.items() if k != "records"}
        out[f"{r['model']}_{r['config']}"]["per_problem_ok"] = [x["ok"] for x in r["records"]]
        md.append(f"| {r['model']} | `{r['config']}` | {r['accuracy']:.3f} | {r['n']} |")
    return out, "\n".join(md)


if __name__ == "__main__":
    os.makedirs(REP, exist_ok=True)
    p, pm = ppl_tables()
    s, sm = spec_tables()
    g, gm = gsm_tables()
    json.dump(p, open(os.path.join(REP, "ppl_wikitext2.json"), "w"), indent=1)
    json.dump(s, open(os.path.join(REP, "spec_acceptance.json"), "w"), indent=1)
    json.dump(g, open(os.path.join(REP, "gsm8k.json"), "w"), indent=1)
    for f in glob.glob(os.path.join(RUNS, "qat_grid_*.json")):
        os.system(f"cp {f} {REP}/")
    print(pm)
    print(sm)
    print(gm)
