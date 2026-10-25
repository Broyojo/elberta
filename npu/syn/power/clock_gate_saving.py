#!/usr/bin/env python3
"""Power a clock gate on every SRAM macro bank would save: each macro group's power with all macros disabled (PrimeTime,
mem_act_tcl.py on all-zero enables) over the cycles the group is not accessed.
   clock_gate_saving.py <macro_energy_active.json> <macro_energy_disabled.json>   (macro_energy.py outputs)"""
import json, sys

on, off = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
tot = 0.0
for k, v in sorted(off.items(), key=lambda kv: -kv[1]["p_w"]):
    s = v["p_w"] * (1 - on[k]["duty"])
    tot += s
    print(f"{k[:44]:44s} active {on[k]['p_w'] * 1e3:6.1f} mW  all disabled {v['p_w'] * 1e3:6.1f} mW  saved {s * 1e3:6.1f} mW")
print(f"total saved {tot * 1e3:.1f} mW")
