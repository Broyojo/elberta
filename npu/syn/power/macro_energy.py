#!/usr/bin/env python3
"""Energy per access of each SRAM macro type from a PrimeTime run with macro enable activity (pt_memact.tcl): the
macros' power (report_power -cell on every memory cell) against their enabled cycles (saif_mem_enables.py).
   macro_energy.py <pt_macros.rpt> <mem_en.json> <f_GHz> [out.json]
pt_macros.rpt: report_power -nosplit -cell [get_cells -hier -filter is_memory_cell==true]"""
import json, re, sys
from collections import defaultdict

rpt, men, f = sys.argv[1], json.load(open(sys.argv[2]))["wrappers"], float(sys.argv[3]) * 1e9
cells = {}
for line in open(rpt):
    t = line.split()
    # Cell  Internal  Switching  Leakage  Total  ... (cell name, then four numbers)
    if len(t) >= 5 and "/" in t[0]:
        try:
            cells[t[0]] = [float(x) for x in t[1:5]]
        except ValueError:
            pass
by = defaultdict(lambda: dict(n=0, p_w=0.0, leak_w=0.0, acc_per_s=0.0, ref=None))
for c, (pi, ps, pl, pt) in cells.items():
    w = re.sub(r"/bk\[\d+\]\.col\[\d+\]\.m$", "", c)
    p = men.get(w)
    if p is None:
        continue
    en = p.get("RW0_en", {}).get("duty", None)
    if en is None:
        en = min(1.0, p.get("R0_en", {}).get("duty", 0.0) + p.get("W0_en", {}).get("duty", 0.0))
    kind = re.sub(r"_\d+(?=/|$)", "", w.split("/")[-2]) + "/" + w.split("/")[-1]
    b = by[kind]
    b["n"] += 1; b["p_w"] += pi + ps; b["leak_w"] += pl; b["acc_per_s"] += en * f
for k, b in by.items():
    b["pj_per_access"] = b["p_w"] / b["acc_per_s"] * 1e12 if b["acc_per_s"] else None
    b["duty"] = b["acc_per_s"] / (b["n"] * f)
    del b["ref"]
rows = sorted(by.items(), key=lambda kv: -kv[1]["p_w"])
print(f"{'macro group':50s} {'n':>4s} {'duty':>7s} {'dyn mW':>8s} {'leak mW':>8s} {'pJ/access':>10s}")
for k, b in rows:
    e = f"{b['pj_per_access']:.1f}" if b["pj_per_access"] else "-"
    print(f"{k[:50]:50s} {b['n']:4d} {b['duty']:7.4f} {b['p_w']*1e3:8.2f} {b['leak_w']*1e3:8.2f} {e:>10s}")
if len(sys.argv) > 4:
    json.dump(dict(rows), open(sys.argv[4], "w"), indent=1)
