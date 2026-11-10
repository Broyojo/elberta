"""Measured decode throughput and power of the reference devices, and their cost per token on Qwen3.5-9B.

  python model/bench/power_summary.py DATA_DIR

DATA_DIR holds, copied from the machines:
  mac/   power_mac.txt (sudo powermetrics --samplers cpu_power,gpu_power -i 1000), power_bench.log (phase timestamps)
  pc/    gpu.txt and rapl.txt (unix time, GPU board W; unix time, CPU package energy in uJ), pres_k0.json, pres_k3.json
Cost per token uses the same formula as the chip (model/compare.py): device cost over 3 years at 50% utilization,
plus electricity. The Mac's power is CPU + GPU + ANE from powermetrics; the PC's is GPU board + CPU package. Neither
counts DRAM, fans or power-supply losses, so --overhead-w adds a fixed allowance for the rest of each system."""
import argparse
import json
import os
import re
import sys
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from compare import usd_per_mtok  # noqa: E402

# launch MSRPs: Mac mini M4 16 GB / 256 GB $599 (October 2024); RTX 4090 $1,599 (October 2022), and with a basic
# host (CPU, board, RAM, PSU, case) of about $700
PRICE = {"Mac mini M4 (16GB)": 599, "RTX 4090 (GPU only)": 1599, "RTX 4090 PC": 1599 + 700}


def mac_power(d):
    """Average CPU+GPU+ANE power (W) of each phase in power_bench.log."""
    samples = []
    t = None
    for line in open(os.path.join(d, "power_mac.txt"), errors="ignore"):
        m = re.match(r"\*\*\* Sampled system activity \((.+?)\) \(", line)
        if m:
            t = datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()
        m = re.match(r"Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW", line)
        if m and t:
            samples.append((t, int(m.group(1)) / 1000))
    ph = {}
    for line in open(os.path.join(d, "power_bench.log")):
        f = line.split()
        if len(f) == 2 and f[1].isdigit():
            ph[f[0]] = int(f[1])

    def avg(a, b):
        v = [w for t, w in samples if a + 2 <= t <= b - 1]  # skip the first seconds of a phase (model load)
        return sum(v) / len(v) if v else None
    return dict(idle=avg(ph["idle"], ph["b1_start"]), b1=avg(ph["b1_start"], ph["b1_end"]),
                b32=avg(ph["b32_start"], ph["b32_end"]))


def pc_power(d, rows):
    gpu = [tuple(map(float, l.split())) for l in open(os.path.join(d, "gpu.txt")) if len(l.split()) == 2]
    rapl = [tuple(map(float, l.split())) for l in open(os.path.join(d, "rapl.txt")) if len(l.split()) == 2]
    cpu = [(t1, (e1 - e0) / 1e6 / (t1 - t0)) for (t0, e0), (t1, e1) in zip(rapl, rapl[1:]) if e1 >= e0 and t1 > t0]
    out = []
    for r in rows:
        a, b = r["wall"]
        g = [w for t, w in gpu if a <= t <= b]
        c = [w for t, w in cpu if a <= t <= b]
        out.append(dict(B=r["B"], gpu_w=sum(g) / len(g) if g else None, cpu_w=sum(c) / len(c) if c else None))
    idle = [w for t, w in gpu if t < gpu[0][0] + 12]
    return out, sum(idle) / len(idle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--overhead-w", type=float, default=15.0, help="rest of each system (RAM, board, fans, PSU loss)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = dict(overhead_w=a.overhead_w, devices=[])
    # Mac mini M4: MLX decode (measured throughput from the batched benchmark)
    mp = mac_power(os.path.join(a.data, "mac"))
    mac_tps = {1: 21.16, 32: 157.46}  # mlx-lm benchmark during the power run (64-token prompts; power_bench.log)
    for B, key in ((1, "b1"), (32, "b32")):
        w = mp[key] + a.overhead_w
        tps = mac_tps[B]
        res["devices"].append(dict(device="Mac mini M4 (16GB)", engine="mlx-lm 0.32", B=B, spec=0, tps_total=tps,
                                   tps_per_agent=tps / B, watts=round(w, 1), j_tok=round(w / tps, 4),
                                   usd_mtok=round(usd_per_mtok(PRICE["Mac mini M4 (16GB)"], tps, w), 4)))
    # RTX 4090: vLLM, without and with MTP speculation
    for k in (0, 3):
        rows = json.load(open(os.path.join(a.data, "pc", f"pres_k{k}.json")))["rows"]
        pw, idle = pc_power(os.path.join(a.data, "pc"), rows)
        for r, p in zip(rows, pw):
            w = (p["gpu_w"] or 0) + (p["cpu_w"] or 0) + a.overhead_w
            for name in ("RTX 4090 PC", "RTX 4090 (GPU only)"):
                res["devices"].append(dict(device=name, engine="vLLM 0.33", B=r["B"], spec=k, tps_total=r["tps_total"],
                                           tps_per_agent=r["tps_per_agent"], watts=round(w, 1),
                                           gpu_w=round(p["gpu_w"], 1), cpu_w=round(p["cpu_w"], 1),
                                           j_tok=round(w / r["tps_total"], 4),
                                           usd_mtok=round(usd_per_mtok(PRICE[name], r["tps_total"], w), 4)))
    res["mac_power"] = mp
    for d in res["devices"]:
        print(f"{d['device']:22s} B={d['B']:2d} k={d['spec']} {d['tps_total']:7.1f} tok/s ({d['tps_per_agent']:6.1f}/agent)"
              f" {d['watts']:6.1f} W {d['j_tok']:.4f} J/tok ${d['usd_mtok']:.4f}/Mtok")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
