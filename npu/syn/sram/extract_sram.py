#!/usr/bin/env python3
"""Extract area / access energy / leakage from TSMC 28HPC+ SRAM macro .lib files
(TT 0.9V 25C) into derived numbers (no foundry data is copied).
usage: extract_sram.py <out.json> <lib files...>"""
import json
import re
import sys


def parse(path):
    txt = open(path).read()
    name = re.search(r"cell\s*\(\s*\"?([\w]+)\"?\s*\)", txt).group(1)
    area = float(re.search(r"\barea\s*:\s*([\d.]+)", txt).group(1))
    leak = re.search(r"cell_leakage_power\s*:\s*([\d.eE+-]+)", txt)
    unit = re.search(r"leakage_power_unit\s*:\s*\"?1?([munp]W)", txt)
    eunit = re.search(r"voltage_unit.*?\n", txt)
    # internal power groups with their 'when' condition; average all table values
    rd, wr = [], []
    for m in re.finditer(r"internal_power\s*\(\s*\)\s*\{(.*?)\n\s*\}\s*\n", txt, flags=re.S):
        body = m.group(1)
        when = re.search(r"when\s*:\s*\"([^\"]*)\"", body)
        vals = [float(v) for v in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?", " ".join(re.findall(r"values\s*\(([^;]*)\)", body)))]
        if not vals or not when:
            continue
        w = when.group(1).replace(" ", "")
        avg = sum(vals) / len(vals)
        if "!WEB" in w or "!WE" in w and "WEB" not in w:
            wr.append(avg)
        elif "WEB" in w:
            rd.append(avg)
    dims = re.search(r"(\d+)[xX](\d+)", name)
    words, bits = int(dims.group(1)), int(dims.group(2))
    return dict(name=name, words=words, bits=bits, kbit=words * bits / 1024, area_um2=area,
                um2_per_bit=area / (words * bits), leak=float(leak.group(1)) if leak else None,
                leak_unit=unit.group(1) if unit else None,
                read_energy=max(rd) if rd else None, write_energy=max(wr) if wr else None)


out = [parse(p) for p in sys.argv[2:]]
json.dump(out, open(sys.argv[1], "w"), indent=1)
for r in sorted(out, key=lambda r: r["kbit"]):
    print(f"{r['name']:40s} {r['kbit']:7.1f}kb area={r['area_um2']:9.1f}um2 {r['um2_per_bit']:.3f}um2/b "
          f"rd={r['read_energy']} wr={r['write_energy']} leak={r['leak']}{r['leak_unit']}")
