"""End-to-end design study: choose product design points on the Pareto
frontier, evaluate the agentic-task metric, and run sensitivity analyses.
Writes docs/results/dse_<model>.json and a markdown summary."""
import argparse
import copy
import json
import os
from dataclasses import asdict, replace

import dse
from compare import PLATFORMS, scaled_tps, usd_per_mtok
from hw import HWConfig
from workloads import MODELS, WEIGHT_BPW

RESULTS = os.path.join(os.path.dirname(__file__), "..", "docs", "results")
RETAIL_MARKUP = 1.5
TDP_W = 25.0  # SoC+DRAM sustained power budget of a fanless/quiet desktop agent box


def hw_from_row(r):
    mt, nt, kt = (int(x) for x in r["mxu"].split("x"))
    return HWConfig(node=r["node"], f_ghz=r["f"], mt=mt, nt=nt, kt=kt, vxu_lanes=r["vxu"], spm_mb=r["spm"],
                    bus_bits=r["bus"], dram_mtps=r["mtps"], dram_gb=r["gb"], mres=dse.mres_for(r["spm"], mt))


def best_design(rows, min_tps, max_B=None):
    """Cheapest $/Mtok design-and-operating point delivering >= min_tps per stream."""
    ok = [r for r in rows if r["tps_stream"] >= min_tps and (max_B is None or r["B"] <= max_B)
          and r.get("peak_w", 0) <= TDP_W]
    return min(ok, key=lambda r: r["usd_mtok"]) if ok else None


def fastest_single(rows):
    """Batch-1 point within 3 % of the highest single-stream speed under the TDP, cheapest among those."""
    ok = [r for r in rows if r["B"] == 1 and r.get("peak_w", 0) <= TDP_W]
    if not ok:
        return None
    top = max(r["tps_stream"] for r in ok)
    return min((r for r in ok if r["tps_stream"] >= 0.97 * top), key=lambda r: r["usd_mtok"])


def summarize(model_key, rows, alpha):
    m = MODELS[model_key]
    out = {"model": m.name, "alpha": alpha, "points": len(rows)}
    picks = {}
    for label, tps, mb in [("single_stream_fast", None, 1), ("single_stream_60", 60, 1),
                           ("multi_agent_60", 60, None), ("multi_agent_30", 30, None)]:
        r = fastest_single(rows) if tps is None else best_design(rows, tps, mb)
        if r is None:
            continue
        hw = hw_from_row(r)
        task = dse.task_cost(hw, m, alpha=alpha, k=3)
        picks[label] = dict(design=r, area=hw.area_breakdown(), die_mm2=hw.die_mm2, bom=hw.bom(),
                            capex=hw.capex, tops=hw.tops, bw_gbs=hw.peak_bw / 1e9, task=task)
    out["picks"] = picks
    # commercial devices on the same model, same methodology (retail prices)
    gb = m.params_active_decode() * WEIGHT_BPW["q4"] / 8 / 1e9
    out["commercial"] = [dict(name=p.name, price=p.price_usd, tps=scaled_tps(p, gb), j_tok=p.power_w / scaled_tps(p, gb),
                              usd_mtok=usd_per_mtok(p.price_usd, scaled_tps(p, gb), p.power_w)) for p in PLATFORMS]
    return out


def sensitivity(model_key, base_rows, alpha):
    """Re-evaluate the balanced design under alternative economic assumptions."""
    m = MODELS[model_key]
    r = best_design(base_rows, 30)
    hw0 = hw_from_row(r)
    res = []
    for name, kw in [("base", {}), ("DRAM $10/GB", dict(usd_per_gb=10)), ("DRAM $22/GB", dict(usd_per_gb=22)),
                     ("volume 100k", dict(volume=1e5)), ("volume 10M", dict(volume=1e7))]:
        hw = replace(hw0, **kw)
        pts = dse.evaluate(hw, m, alpha=alpha)
        best = min(pts, key=lambda p: p["usd_mtok"] if p["tps_stream"] >= 30 else 1e9)
        res.append(dict(case=name, capex=hw.capex, usd_mtok=best["usd_mtok"], tps=best["tps_stream"], B=best["B"], k=best["k"]))
    # layout factor from the routed GEMM engine with its SRAMs (docs/results/pnr): standard cells 1.57x the DC
    # logic area (small arrays as flops, pipeline and buffers) at the ~45 % density this flow routes cleanly
    import hw as H
    saved_pnr = H.LOGIC_PNR
    H.LOGIC_PNR = 3.5
    hw = replace(hw0)
    pts = dse.evaluate(hw, m, alpha=alpha)
    best = min(pts, key=lambda p: p["usd_mtok"] if p["tps_stream"] >= 30 else 1e9)
    res.append(dict(case="layout factor 3.5 (routed GEMM engine)", capex=hw.capex, die_mm2=hw.die_mm2, usd_mtok=best["usd_mtok"],
                    tps=best["tps_stream"], B=best["B"], k=best["k"]))
    H.LOGIC_PNR = saved_pnr
    for util in (0.1, 1.0):
        pts = dse.evaluate(hw0, m, alpha=alpha, util=util)
        best = min(pts, key=lambda p: p["usd_mtok"] if p["tps_stream"] >= 30 else 1e9)
        res.append(dict(case=f"utilisation {int(util * 100)}%", capex=hw0.capex, usd_mtok=best["usd_mtok"],
                        tps=best["tps_stream"], B=best["B"], k=best["k"]))
    # numerics: INT4 KV cache (KN/NK INT4 GEMM, Hadamard-rotated), the other LM head format, and the Gated-DeltaNet
    # state kept in fp32 instead of the base fp16
    other = "q8" if dse.headfmt(m) == "q4" else "q4"
    hname = "LM head Q8" if other == "q8" else "LM head Q4 (GPTQ)"
    okv = "q8" if dse.kvfmt(m) == "q4r" else "q4r"  # the other KV-cache format
    kname = "KV cache INT8" if okv == "q8" else "KV cache INT4 (rotated, npu-llm --kv int4)"
    for name, kv, sb, head in ((kname, okv, None, None), (hname, None, None, other),
                               (kname.split(" (")[0].replace("cache ", "") + " + " + hname[:10], okv, None, other),
                               ("DeltaNet state fp32", None, 4, None)):
        if sb and not m.la_v_heads:
            continue
        dse.NUMERICS["kvfmt"] = kv
        dse.NUMERICS["headfmt"] = head
        mm = replace(m, la_state_bytes=sb) if sb else m
        pts = dse.evaluate(hw0, mm, alpha=alpha)
        dse.NUMERICS["kvfmt"] = None
        dse.NUMERICS["headfmt"] = None
        best = min(pts, key=lambda p: p["usd_mtok"] if p["tps_stream"] >= 30 else 1e9)
        res.append(dict(case=name, capex=hw0.capex, usd_mtok=best["usd_mtok"], tps=best["tps_stream"], B=best["B"], k=best["k"]))
    for a in (0.6, 0.85):
        saved = dse.ACCEPT.pop(m.name, None)  # constant i.i.d. acceptance instead of the measured per-k table
        pts = dse.evaluate(hw0, m, alpha=a)
        if saved:
            dse.ACCEPT[m.name] = saved
        best = min(pts, key=lambda p: p["usd_mtok"] if p["tps_stream"] >= 30 else 1e9)
        res.append(dict(case=f"draft acceptance {a} at every position", capex=hw0.capex, usd_mtok=best["usd_mtok"], tps=best["tps_stream"],
                        B=best["B"], k=best["k"]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--rows", default=None, help="reuse a dse.py --out JSON")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    rows = json.load(open(a.rows)) if a.rows else dse.sweep(a.model, alpha=a.alpha)
    s = summarize(a.model, rows, a.alpha)
    s["sensitivity"] = sensitivity(a.model, rows, a.alpha)
    json.dump(s, open(os.path.join(RESULTS, f"study_{a.model}.json"), "w"), indent=1, default=float)
    for k, v in s["picks"].items():
        d = v["design"]
        print(f"{k:16s} {d['node']} {d['mxu']} vxu{d['vxu']} {d['bus']}b@{d['mtps']} {d['gb']}GB B={d['B']} k={d['k']}: "
              f"{d['tps_stream']:.0f} tok/s/stream {d['tps_total']:.0f} tot ${d['usd_mtok']:.4f}/Mtok {d['j_tok']:.3f} J/tok "
              f"die {v['die_mm2']:.0f}mm2 capex ${v['capex']:.0f}  task {v['task']['task_s']:.1f}s ${v['task']['task_usd']*1000:.3f}m")
    for c in s["sensitivity"]:
        print(f"  {c['case']:22s} capex ${c['capex']:.0f} ${c['usd_mtok']:.4f}/Mtok @ {c['tps']:.0f} tok/s B={c['B']} k={c['k']}")
