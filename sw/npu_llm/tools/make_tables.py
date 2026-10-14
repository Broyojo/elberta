#!/usr/bin/env python
"""Markdown tables for reports/validation.md from runs/validation/*.json,
runs/bench/*.json and trace JSONs (reports/traces/*.json)."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def validation(paths):
    print("| model | run (weights / KV / mode) | vs | top-1 | max abs logit diff | min cosine | mean KL |")
    print("|---|---|---|---|---|---|---|")
    for p in paths:
        d = json.load(open(p))
        for r in sorted(d["runs"], key=lambda r: (r["run"].split("_")[0], ["prefill", "decode", "verify"].index(r["vmode"]) if r.get("vmode") in ("prefill", "decode", "verify") else 3, r["run"], r["ref"])):
            if d["name"].endswith("-qat") and r["run"].startswith("exact"):
                continue  # exact weights of the non-QAT checkpoint vs the QAT reference: not meaningful
            print(f"| {d['name']}{' (' + str(d['len']) + ' tok)' if d['len'] > 200 else ''} | {r['run']} | {r['ref']} | "
                  f"{r['top1_agree_n']}/{r['positions']} | {r['max_abs_diff']:.3g} | {r['min_cosine']:.6f} | {r['mean_kl']:.2g} |")


def bench(paths):
    print("| model | config | tokens/step | draft acceptance | accept histogram (n drafts accepted) | descriptors/step | npu.exec/step | output == greedy |")
    print("|---|---|---|---|---|---|---|---|")
    for p in paths:
        d = json.load(open(p))
        n = len(d["prompts"])
        for c, a in d["configs"].items():
            acc = f"{100 * a['acceptance']:.1f}%" if a["draft_tokens"] else "-"
            print(f"| {d['name']} | {c} | {a['tokens_per_step']:.2f} | {acc} | {a.get('accept_hist') or '-'} | "
                  f"{a['descs_per_step']:.0f} | {a['execs_per_step']:.2f} | {a['identical_to_greedy']}/{n} |")


def traces(paths):
    print("| trace | graph | descriptors (GEMM/VEC/move/reg) | DRAM MB (rd+wr) | INT MACs (M) | FP MACs (M) | VXU lane-ops (M) |")
    print("|---|---|---|---|---|---|---|")
    for p in paths:
        d = json.load(open(p))
        t = d["totals"]
        print(f"| {os.path.basename(p)} | {d['graph']} | {t['descriptors']} ({t['gemm']}/{t['vec']}/{t['move']}/{t['reg']}) | "
              f"{t['dram_bytes'] / 1e6:.1f} | {t['int_macs'] / 1e6:.1f} | {t['fp_macs'] / 1e6:.1f} | {t['vxu_lane_ops'] / 1e6:.1f} |")


if __name__ == "__main__":
    os.chdir(ROOT)
    what = sys.argv[1]
    files = sys.argv[2:]
    {"validation": validation, "bench": bench, "traces": traces}[what](files)
