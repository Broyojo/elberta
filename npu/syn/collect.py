#!/usr/bin/env python3
"""Collect DC results (area, timing, power groups) from npu/syn/out/*/dc into one JSON.

    collect.py [out_dir] > results.json

Only derived numbers leave the server; no library data is copied.
"""
import json, os, re, sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def num(s):
    try:
        return float(s)
    except ValueError:
        return None


def parse_area(path):
    r, hier = {}, {}
    keys = {"Combinational area": "comb", "Buf/Inv area": "bufinv", "Noncombinational area": "seq",
            "Macro/Black Box area": "macro", "Total cell area": "total", "Number of cells": "cells",
            "Number of sequential cells": "seq_cells", "Number of macros/black boxes": "blackboxes"}
    in_hier = False
    top = None
    for line in open(path):
        m = re.match(r"\s*([A-Za-z/ ]+?):\s+([\d.]+)", line)
        if m and m.group(1).strip() in keys:
            r[keys[m.group(1).strip()]] = num(m.group(2))
        if line.startswith("Hierarchical cell"):
            in_hier = True
            continue
        if in_hier:
            f = line.split()
            if len(f) >= 7 and num(f[1]) is not None:
                if top is None:
                    top = f[0]
                    r["top_local"] = num(f[3]) + num(f[4])
                elif "/" not in f[0]:
                    hier[f[0]] = {"area": num(f[1]), "module": f[6]}
    r["children"] = hier
    return r


def parse_timing(path):
    r = {}
    txt = open(path).read()
    m = re.search(r"slack \((MET|VIOLATED)[^)]*\)\s+(-?[\d.]+)", txt)
    if m:
        r["slack_ns"] = num(m.group(2))
        r["met"] = m.group(1) == "MET"
    m = re.findall(r"clock \S+ \(rise edge\)\s+([\d.]+)\s+([\d.]+)", txt)
    if m:
        r["period_ns"] = max(num(a) for a, _ in m)
    return r


UNIT = {"W": 1e3, "mW": 1.0, "uW": 1e-3, "nW": 1e-6, "pW": 1e-9}


def parse_power(path):
    """Power groups (mW): internal, switching, leakage, total."""
    r = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 5 and f[0] in ("clock_network", "register", "combinational", "sequential", "memory", "black_box"):
            v = [num(x) for x in f[1:5]]
            if None in v:
                continue
            # columns: internal(mW) switching(mW) leakage(nW) total(mW)
            r[f[0]] = {"internal": v[0], "switching": v[1], "leakage": v[2] * 1e-6, "total": v[3]}
        m = re.match(r"Total Dynamic Power\s+=\s+([\d.e+-]+)\s+(\w+)", line.strip())
        if m:
            r["dynamic_total"] = num(m.group(1)) * UNIT[m.group(2)]
        m = re.match(r"Cell Leakage Power\s+=\s+([\d.e+-]+)\s+(\w+)", line.strip())
        if m:
            r["leakage_total"] = num(m.group(1)) * UNIT[m.group(2)]
    return r


def mem_bits(rtl_dir):
    """Black-boxed memories (--repl-seq-mem): count instances of each wrapper that holds an *_ext macro."""
    out = {}
    if not os.path.isdir(rtl_dir):
        return out
    for f in os.listdir(rtl_dir):
        if not f.endswith(".sv"):
            continue
        txt = open(os.path.join(rtl_dir, f)).read()
        mods = re.findall(r"^module (\w+)\((.*?)^endmodule", txt, re.S | re.M)
        for name, body in mods:
            if not re.search(r"^\s+\w+_ext \w+", body, re.M):
                continue
            a = re.search(r"input\s+\[(\d+):0\]\s+R0_addr", body)
            d = re.search(r"output\s+\[(\d+):0\]\s+R0_data", body)
            if not (a and d):
                continue
            words, width = 2 ** (int(a.group(1)) + 1), int(d.group(1)) + 1
            n = len(re.findall(r"^\s+%s \w+ \(" % re.escape(name), txt, re.M))
            out[name] = {"words": words, "bits": width, "instances": n, "total_bits": words * width * n}
    return out


def parse_fc(d):
    """Fusion Compiler route + PrimeTime sign-off of one block."""
    r = {}
    q = os.path.join(d, "qor.3.route.rpt")
    if os.path.isfile(q):
        txt = open(q).read()
        sl = re.findall(r"Critical Path Slack:\s+(-?[\d.]+)", txt)
        r["fc_slack_ns"] = min(num(x) for x in sl) if sl else None
        m = re.search(r"Cell Area \(netlist\):\s+([\d.]+)", txt)
        r["cell_area"] = num(m.group(1)) if m else None
    u = os.path.join(d, "util.route.rpt")
    if os.path.isfile(u):
        m = re.search(r"Utilization Ratio:\s+([\d.]+)", open(u).read())
        r["utilization"] = num(m.group(1)) if m else None
    t = os.path.join(d, "pt_timing.rpt")
    if os.path.isfile(t):
        m = re.search(r"slack \([^)]*\)\s+(-?[\d.]+)", open(t).read())
        r["pt_slack_ns"] = num(m.group(1)) if m else None
    pw = os.path.join(d, "pt_power.rpt")
    if os.path.isfile(pw):
        txt = open(pw).read()
        for key, lab in (("internal", "Cell Internal Power"), ("switching", "Net Switching Power"),
                         ("leakage", "Cell Leakage Power"), ("total", "Total Power")):
            m = re.search(lab + r"\s+=\s+([\d.e+-]+)", txt)
            if m:
                r["pt_" + key + "_w"] = num(m.group(1))
    return r


res = {}
for tag in sorted(os.listdir(OUT)):
    fcd = os.path.join(OUT, tag, "fc")
    if os.path.isfile(os.path.join(fcd, "qor.3.route.rpt")):
        res.setdefault("_pnr", {})[tag] = parse_fc(fcd)
    d = os.path.join(OUT, tag, "dc")
    if not os.path.isfile(os.path.join(d, "qor.rpt")) or not os.path.isfile(os.path.join(d, "area.rpt")):
        continue
    e = {"area": parse_area(os.path.join(d, "area.rpt"))}
    if os.path.isfile(os.path.join(d, "timing.rpt")):
        e["timing"] = parse_timing(os.path.join(d, "timing.rpt"))
    e["power"] = {}
    for f in sorted(os.listdir(d)):
        m = re.match(r"power(?:_(\w+))?\.rpt$", f)
        if m and not (m.group(1) or "").startswith("hier"):
            e["power"][m.group(1) or "default"] = parse_power(os.path.join(d, f))
    e["memories"] = mem_bits(os.path.join(OUT, tag, "rtl"))
    res[tag] = e
json.dump(res, sys.stdout, indent=1, sort_keys=True)
print()
