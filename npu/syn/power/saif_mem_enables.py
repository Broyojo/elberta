#!/usr/bin/env python3
"""Enable activity of every SRAM wrapper (*_ext module from npu/syn/fc/mem_macros.py) in an RTL SAIF: for each wrapper
instance, the fraction of time its read / write / read-write port is enabled and its write mode set, plus toggle rates.
The routed netlist instantiates the TSMC macros inside these wrappers (same instance path), so the result can be put on
the macros' CEB / WEB pins in PrimeTime where the RTL SAIF itself cannot reach them.
   saif_mem_enables.py <rtl.saif> <strip prefix, e.g. TestDriver/testHarness/chiptop0> <out.json>"""
import json, re, sys

saif, strip, out = sys.argv[1], sys.argv[2].strip("/").split("/"), sys.argv[3]
PORTS = ("R0_en", "W0_en", "RW0_en", "RW0_wmode")
tok = re.compile(r"\(|\)|[^\s()]+")
stack, res, dur = [], {}, None
cur_net, vals = None, {}
pending = None  # what the last word introduced: INSTANCE name, NET name, ...
depth_inst = []  # paren depth at which each INSTANCE opened
depth = 0
with open(saif) as f:
    for line in f:
        for t in tok.findall(line):
            if t == "(":
                depth += 1
                continue
            if t == ")":
                if depth_inst and depth_inst[-1] == depth:
                    depth_inst.pop(); stack.pop()
                depth -= 1
                continue
            if pending == "INSTANCE":
                stack.append(t); depth_inst.append(depth); pending = None; continue
            if pending == "DURATION":
                dur = float(t); pending = None; continue
            if pending in ("T0", "T1", "TX", "TZ", "TB", "TC", "IG", "IK"):
                if cur_net is not None and pending in ("T1", "TC"):
                    vals[pending] = float(t)
                pending = None
                continue
            if t in ("INSTANCE", "DURATION", "T0", "T1", "TX", "TZ", "TB", "TC", "IG", "IK"):
                pending = t
                continue
            if stack and stack[-1].endswith("_ext") and t in PORTS:
                cur_net = t; vals = {}
                key = "/".join(stack)
                res.setdefault(key, {})[t] = vals
                continue
            if cur_net and t not in ("NET", "PORT"):
                cur_net = None
out_d = {}
for path, ports in res.items():
    parts = path.split("/")
    if parts[:len(strip)] == strip:
        parts = parts[len(strip):]
    out_d["/".join(parts)] = {p: {"duty": v.get("T1", 0.0) / dur, "toggles_per_s": v.get("TC", 0.0) / (dur * 1e-12)}
                             for p, v in ports.items()}
json.dump({"duration_ps": dur, "wrappers": out_d}, open(out, "w"), indent=1)
print(len(out_d), "wrappers")
