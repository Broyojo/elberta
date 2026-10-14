#!/usr/bin/env python
"""Assemble reports/validation.md from validation / benchmark / trace / agent JSONs.
  build_report.py <runs_dir>   (runs_dir with validation/, bench/, traces/, agent_demo/)"""
import glob
import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import make_tables  # noqa: E402
import trace_summary  # noqa: E402


def cap(fn, *a):
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn(*a)
    return buf.getvalue()


def main():
    runs = sys.argv[1]
    order = ["qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-0.8b_long", "gemma4-e4b",
             "gemma4-e4b_long", "gemma4-e4b-qat", "gemma4-12b", "gemma4-12b_long"]
    vfiles = [os.path.join(runs, "validation", n + ".json") for n in order
              if os.path.exists(os.path.join(runs, "validation", n + ".json"))]
    tmpl = open(os.path.join(ROOT, "reports", "validation_template.md")).read()
    tables = {
        "VALIDATION_TABLE": cap(make_tables.validation, vfiles),  # (QAT E4B: only quantised rows, see notes)
        "BENCH_TABLE": cap(make_tables.bench, sorted(glob.glob(os.path.join(runs, "bench", "*q4.json")))),
    }
    sys.argv = ["x", os.path.join(runs, "traces"), os.path.join(runs, "bench")]
    tables["TRACE_TABLE"] = cap(trace_summary.main)
    extra = []
    for f in sorted(glob.glob(os.path.join(runs, "validation", "gemma4-12b_*vs*.json"))):
        r = json.load(open(f))
        extra.append(f"| {r['label']} | {r['top1_agree_n']}/{r['positions']} | {r['max_abs_diff']:.3g} | "
                     f"{r['min_cosine']:.6f} | {r['mean_kl']:.2g} |")
    tables["KV8_TABLE"] = ("| comparison (Gemma-4-12B, teacher-forced) | top-1 | max abs logit diff | min cosine | mean KL |\n"
                           "|---|---|---|---|---|\n" + "\n".join(extra) + "\n") if extra else "(pending)\n"
    div = []
    for f in sorted(glob.glob(os.path.join(runs, "bench", "divergence_*.json"))):
        for r in json.load(open(f)):
            if not r["identical"]:
                div.append(f"| {os.path.basename(f)[11:-5]} | {r['prompt']} | {r['first_diff']} | {r['greedy_tok']} / {r['spec_tok']} | "
                           f"{r['logit_greedy']:.4f} / {r['logit_spec']:.4f} | {r['top2_margin']:.4f} |")
    tables["DIV_TABLE"] = ("| config | prompt | first differing token | greedy / spec token | logits | top-2 margin |\n"
                           "|---|---|---|---|---|---|\n" + "\n".join(div) + "\n") if div else "(pending)\n"
    ex = []
    for f in sorted(glob.glob(os.path.join(runs, "bench", "*q4.json"))):
        b = json.load(open(f))
        g = b["configs"].get("greedy", {})
        for i, t in enumerate(g.get("texts", [])[:3]):
            ex.append(f"**{b['name']}** — *{b['prompts'][i]}*\n\n```\n{t.strip()}\n```\n")
    tables["EXAMPLES"] = "\n".join(ex)
    rv = "(pending)"
    rj, hj = os.path.join(runs, "riscv_qemu.json"), os.path.join(runs, "host_ref.json")
    if os.path.exists(rj) and os.path.exists(hj):
        r, h = json.load(open(rj)), json.load(open(hj))
        log = open(os.path.join(runs, "riscv_qemu.log")).read()
        real = [l for l in log.splitlines() if l.startswith("real")]
        same = r["outputs"] == h["outputs"]
        rv = (f"Qwen3.5-0.8B W4A8 + KV8, chat prompt \"Explain what a transistor is in two sentences.\", 24 tokens:\n\n"
              f"* output tokens identical to the host-emulation build: **{same}**\n"
              f"* text: `{r['texts'][0].strip()}`\n"
              f"* {r['steps']} decode steps, {r['descs'] / max(1, r['steps']):.0f} descriptors and "
              f"{r['execs'] / max(1, r['steps']):.2f} `npu.exec` per step; wall clock {real[0].split()[1] if real else '?'} "
              f"(QEMU TCG for the CPU side, functional model for the NPU side)\n")
    tables["RISCV"] = rv
    for k, v in tables.items():
        tmpl = tmpl.replace("@@" + k + "@@", v.rstrip() + "\n")
    open(os.path.join(ROOT, "reports", "validation.md"), "w").write(tmpl)
    print("wrote reports/validation.md")


if __name__ == "__main__":
    main()
