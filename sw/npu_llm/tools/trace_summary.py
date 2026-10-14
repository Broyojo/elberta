#!/usr/bin/env python
"""Per-model summary of descriptor traces (runs/traces/<model>/...): descriptors,
DRAM bytes, MACs and VXU lane-ops per step / per token, with and without speculation.
  trace_summary.py <traces_dir> [bench_dir]   -> markdown on stdout"""
import glob
import json
import os
import sys


def load(p):
    return json.load(open(p))["totals"]


def first(d, pat):
    f = sorted(glob.glob(os.path.join(d, pat)), key=lambda x: int(os.path.basename(x).split("_")[1]))
    return f


def row(name, files, tokens, note=""):
    t = [load(f) for f in files]
    if not t:
        return None
    s = {k: sum(x[k] for x in t) for k in ("descriptors", "dram_bytes", "int_macs", "fp_macs", "vxu_lane_ops", "gemm")}
    return (f"| {name} | {s['descriptors']} | {s['gemm']} | {s['dram_bytes'] / 1e6:.0f} | {tokens:g} | "
            f"{s['dram_bytes'] / 1e6 / tokens:.0f} | {(s['int_macs'] + s['fp_macs']) / 1e9 / tokens:.2f} | "
            f"{s['vxu_lane_ops'] / 1e6 / tokens:.0f} | {note} |")


def main():
    root = sys.argv[1]
    bench = sys.argv[2] if len(sys.argv) > 2 else None
    print("| model / step | descriptors | GEMM descs | DRAM MB / step | tokens / step | DRAM MB / token | GMAC / token | "
          "VXU M lane-ops / token | note |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in sorted(os.listdir(root)):
        d = os.path.join(root, m)
        if not os.path.isdir(d):
            continue
        bj = None
        if bench and os.path.exists(os.path.join(bench, m + ".json")):
            bj = json.load(open(os.path.join(bench, m + ".json")))["configs"]
        out = []
        f = first(os.path.join(d, "prefill64"), "*.json")
        if f:
            out.append(row(f"{m} prefill chunk (64 tok)", f[:1], 64))
        f = first(os.path.join(d, "decode_ctx32"), "*.json")
        if f:
            out.append(row(f"{m} decode (ctx ~30)", f[:1], 1))
        f = first(os.path.join(d, "decode_ctx1k"), "*.json")
        if f:
            pos = json.load(open(f[0])).get("seq0_pos_before", "?")
            out.append(row(f"{m} decode (ctx {pos})", f[:1], 1))
        for sub, label, cfg in (("mtp_k3", "MTP k=3 round", "mtp_k3"), ("mtp_k3_dv32k", "MTP k=3 round, draft vocab 32k", "mtp_k3_dv32k")):
            f = first(os.path.join(d, sub), "*.json")
            if len(f) >= 3:
                tps = bj[cfg]["tokens_per_step"] if bj and cfg in bj else None
                note = "verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts"
                if tps is None:
                    tps, note = 1.0, note + " (per round; tokens/round from the benchmark)"
                else:
                    note += f"; tokens/round {tps:.2f} from the benchmark"
                out.append(row(f"{m} {label}", f[:3], round(tps, 2), note))
        f = first(os.path.join(d, "ngram_k4"), "*T5*.json") if os.path.isdir(os.path.join(d, "ngram_k4")) else []
        if f:
            out.append(row(f"{m} verify T=5 (n-gram k=4)", f[:1], 1, "one verify step, all 5 rows"))
        f = first(os.path.join(d, "batch4"), "*B4_T1*.json") if os.path.isdir(os.path.join(d, "batch4")) else []
        if f:
            out.append(row(f"{m} batched decode B=4", f[-1:], 4, "4 sequences, 1 token each"))
        for r in out:
            if r:
                print(r)


if __name__ == "__main__":
    main()
