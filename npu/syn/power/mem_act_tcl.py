#!/usr/bin/env python3
"""PrimeTime commands that put the RTL enable activity of every SRAM wrapper (saif_mem_enables.py) on its macros' CEB / WEB
pins: CEB static probability = 1 - (fraction of cycles the port is enabled), WEB = 1 - (fraction writing), toggle rates
from the RTL enable signals.
   mem_act_tcl.py <mem_en.json> <out.tcl> [--gated-clock <f_GHz>]
--gated-clock: also give each macro's CLK pin only the clock edges of its enabled cycles, as a clock gate enabled with
the access delivers them (mem_macros.py MEM_CLOCK_GATE=1): an estimate on a netlist routed without the gates."""
import json, sys

d = json.load(open(sys.argv[1]))["wrappers"]
gclk = float(sys.argv[sys.argv.index("--gated-clock") + 1]) if "--gated-clock" in sys.argv else None
o = []
for path, p in sorted(d.items()):
    if "RW0_en" in p:
        en, we = p["RW0_en"]["duty"], min(p["RW0_en"]["duty"], p.get("RW0_wmode", {}).get("duty", 0.0))
        tr = p["RW0_en"]["toggles_per_s"]
    else:
        r, w = p.get("R0_en", {}).get("duty", 0.0), p.get("W0_en", {}).get("duty", 0.0)
        en, we = min(1.0, r + w), w
        tr = p.get("R0_en", {}).get("toggles_per_s", 0.0) + p.get("W0_en", {}).get("toggles_per_s", 0.0)
    trn = tr * 1e-9  # toggles per ns (library time unit)
    o.append(f'foreach_in_collection m [get_cells -quiet -hier -filter "is_memory_cell == true && full_name =~ {path}/*"] {{')
    o.append(f'  set n [get_object_name $m]')
    o.append(f'  set_switching_activity [get_pins -quiet $n/CEB] -static_probability {1 - en:.6f} -toggle_rate {trn:.6g}')
    o.append(f'  set_switching_activity [get_pins -quiet $n/WEB] -static_probability {1 - we:.6f} -toggle_rate {trn:.6g}')
    if gclk:
        o.append(f'  set_switching_activity [get_pins -quiet $n/CLK] -static_probability {en / 2:.6f} -toggle_rate {2 * en * gclk:.6g}')
    o.append("}")
open(sys.argv[2], "w").write("\n".join(o) + "\n")
print(len(d), "wrappers")
