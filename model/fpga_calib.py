#!/usr/bin/env python3
"""Check the performance model against the FPGA prototype: the product NPU tile (NpuFpgaPerfConfig) at 50 MHz
with one 64-byte memory port, decoding Qwen3.5-2B / 4B / 9B (q4, greedy, ~40-token context) on Linux.
Measured cycles per token: docs/results/fpga/qwen_runs_socperf_v2.json.
   python3 model/fpga_calib.py [stream B/cycle measured for the build]   -> docs/results/fpga/model_vs_fpga.json"""
import json, os, sys
from dataclasses import replace
from hw import HWConfig, run_ops
from workloads import MODELS, decode_step_ops

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
F = 0.05  # GHz
runs = json.load(open(os.path.join(ROOT, "docs/results/fpga/qwen_runs_socperf_v2.json")))
# FPGA tile: 4 x 8 MXU (x 32), 16 vector lanes, 2 MB L2, one 64-byte memory port = 3.2 GB/s at 50 MHz
base = HWConfig(name="fpga-perf-tile", node="N28", f_ghz=F, mt=4, nt=8, kt=32, vxu_lanes=16, sfu_lanes=4,
                spm_mb=0.5, l2_mb=2.0, cpu_cores=1, bus_bits=512, dram_mtps=50, dram_gb=12)
stream = float(sys.argv[1]) if len(sys.argv) > 1 else None
out = []
for key, tag in (("qwen3.5-2b", "qwen3.5-2b-q4"), ("qwen3.5-4b", "qwen3.5-4b-q4"), ("qwen3.5-9b", "qwen3.5-9b-q4")):
    r = next(x for x in runs if x["model"] == tag and x["mode"] == "greedy")
    meas = r["decode_s"] / r["steps"] * F * 1e9
    ctx = r["prompt_tokens"] + r["gen_tokens"] // 2
    m = MODELS[key]
    row = {"model": key, "measured_mcycles": meas / 1e6}
    for label, hw in (("model_default", base),
                      ("model_measured_stream", replace(base, dram_eff=stream / 64) if stream else None)):
        if hw is None: continue
        t, _ = run_ops(hw, decode_step_ops(m, ctx))
        row[label + "_mcycles"] = t * F * 1e9 / 1e6
    out.append(row)
    print(json.dumps(row))
json.dump(out, open(os.path.join(ROOT, "docs/results/fpga/model_vs_fpga.json"), "w"), indent=1)
