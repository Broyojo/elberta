#!/usr/bin/env python3
"""Per-op NPU profile of a decode step on the FPGA SoC, from a board log of fpga/host/runs/chat.sh (the CSV that
npu-llm writes with NL_HWPROF, printed between "=== prof.csv begin" / "end"), or from the CSV itself.

   prof_analyze.py <board log | prof.csv> [--block N] [--graph SUBSTR] [--json out.json]

The decode graph is the one-token step (name with "_T1_"); its descriptors ran once per generated token.  Rows are
grouped by label (layer stripped): busy cycles per token, share, bytes read per token, read B/cycle, TLB-miss cycles
(cycles a DMA request waited on a page walk; the DMA issues nothing else meanwhile)."""
import csv, io, json, re, sys
from collections import defaultdict

OPS = {0x10: "GEMM", 0x20: "VEC", 0x30: "GATHER", 0x31: "COPY2D"}
PERF = ["busy", "bytes_rd", "bytes_wr", "macs", "fmacs", "vec_elems", "descs", "tlb"]


def load_rows(path, block=0):
    """block: which CSV of the log (fpga/host/runs/gdn.sh prints one per run)"""
    text = open(path, errors="replace").read().replace("\r", "")
    blocks = re.findall(r"=== prof\.csv begin[^\n]*\n(.*?)=== prof\.csv end", text, re.S)
    body = blocks[block] if blocks else text
    return list(csv.DictReader(io.StringIO(body[body.index("graph,idx"):])))


def analyze(rows, graph_sub="_T1_"):
    graphs = sorted({r["graph"] for r in rows})
    dec = [g for g in graphs if graph_sub in g]
    if not dec:
        raise SystemExit(f"no graph matching {graph_sub!r} in {graphs}")
    rs = [r for r in rows if r["graph"] in dec]
    # graphs that alternate (npu-llm --dn-lazy: two verify variants, two fix-up phases) each run part of the steps
    steps = sum(max(int(r["calls"]) for r in rs if r["graph"] == g) for g in dec)
    tot = defaultdict(float)
    cat = defaultdict(lambda: defaultdict(float))
    op = defaultdict(lambda: defaultdict(float))
    for r in rs:
        lab = r["label"]
        o = OPS.get(int(r["opcode"]), "other")
        for k in PERF:
            v = float(r[k])
            tot[k] += v
            cat[lab][k] += v
            op[o][k] += v
        cat[lab]["n"] += int(r["calls"]) / steps
        op[o]["n"] += int(r["calls"]) / steps
    out = {"graphs": dec, "steps": steps, "per_token": {k: tot[k] / steps for k in PERF},
           "by_label": {}, "by_opcode": {}}
    for name, src, dst in (("label", cat, out["by_label"]), ("opcode", op, out["by_opcode"])):
        for k, v in sorted(src.items(), key=lambda kv: -kv[1]["busy"]):
            dst[k] = {"descs_per_token": v["n"], **{p: v[p] / steps for p in PERF},
                      "share": div(v["busy"], tot["busy"]), "rd_B_per_cycle": div(v["bytes_rd"], v["busy"])}
    return out


def div(a, b):
    return a / b if b else 0.0


def show(a):
    pt = a["per_token"]
    print(f"graphs {a['graphs']}, {a['steps']} tokens; per token: {pt['busy'] / 1e6:.2f} M busy cycles, "
          f"{pt['bytes_rd'] / 1e6:.1f} MB read ({div(pt['bytes_rd'], pt['busy']):.1f} B/cycle), "
          f"TLB-miss cycles {pt['tlb'] / 1e6:.2f} M ({div(pt['tlb'], pt['busy']):.1%}), {pt['descs']:.0f} descriptors")
    for title, d in (("opcode", a["by_opcode"]), ("label", a["by_label"])):
        print(f"\n{title:<16} {'desc/tok':>8} {'Mcyc/tok':>9} {'share':>6} {'MB rd/tok':>9} {'B/cyc':>6} {'TLB %':>6}")
        for k, v in d.items():
            print(f"{k:<16} {v['descs_per_token']:8.1f} {v['busy'] / 1e6:9.3f} {v['share']:6.1%} "
                  f"{v['bytes_rd'] / 1e6:9.2f} {v['rd_B_per_cycle']:6.1f} {div(v['tlb'], v['busy']):6.1%}")


if __name__ == "__main__":
    args = sys.argv[1:]
    graph = "_T1_"
    jout = None
    block = 0
    if "--block" in args:
        i = args.index("--block"); block = int(args[i + 1]); del args[i:i + 2]
    if "--graph" in args:
        i = args.index("--graph"); graph = args[i + 1]; del args[i:i + 2]
    if "--json" in args:
        i = args.index("--json"); jout = args[i + 1]; del args[i:i + 2]
    a = analyze(load_rows(args[0], block), graph)
    show(a)
    if jout:
        json.dump(a, open(jout, "w"), indent=1)
