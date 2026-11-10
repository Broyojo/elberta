"""Every model-derived number in the tech report, from model/ (run from the repo root: python3 paper/report_numbers.py).

Writes paper/report_numbers.json: the selected chip, its area and bill of materials, Qwen3.5-9B operating points and step
breakdown, the selected chip evaluated on each target model, the shared-prefix operating points and the
sensitivity cases of docs/results/study_qwen3.5-9b.json."""
import collections
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model"))
import dse  # noqa: E402
from compare import PLATFORMS, scaled_tps, usd_per_mtok  # noqa: E402
from dse import ELEC_USD_PER_KWH, MODELS, decode_point, headfmt, kvfmt, mres_for, prefill_time, usd_per_s  # noqa: E402
from hw import HWConfig  # noqa: E402
from workloads import WEIGHT_BPW, decode_step_ops  # noqa: E402

ALPHA = 0.875
SEL = dict(name="selected", node="N4", f_ghz=1.7, mt=16, nt=32, kt=32, vxu_lanes=768, spm_mb=2.0, bus_bits=256,
           dram_mtps=9600, dram_gb=12.0)


def chip(**kw):
    c = dict(SEL, **kw)
    return HWConfig(**c, mres=mres_for(c["spm_mb"], c["mt"]))


def point(hw, m, B, k, prefix=0, ctx=8192):
    t, e, toks = decode_point(hw, m, ctx, B, k, ALPHA, prefix=prefix)
    usd = (usd_per_s(hw, 0.5) * t + e / 3.6e6 * ELEC_USD_PER_KWH) / toks * 1e6
    return dict(B=B, k=k, step_ms=t * 1e3, tps_stream=toks / B / t, tps_total=toks / t, usd_mtok=usd, j_tok=e / toks)


def main():
    out = {}
    hw = chip()
    m9 = MODELS["qwen3.5-9b"]
    out["chip"] = dict(SEL, tiles=hw.npu_ports, vxu_engines_per_tile=hw.vxu_engines, vxu_lanes_per_engine=hw.vxu_vl,
                       tops=hw.tops, bw_gbs=hw.peak_bw / 1e9, die_mm2=hw.die_mm2, area=hw.area_breakdown(),
                       bom=hw.bom(), capex=hw.capex, peak_w=hw.peak_power_w())
    # Qwen3.5-9B: one agent (fastest draft length), 32 agents at k = 3, the agentic task
    one = max((point(hw, m9, 1, k) for k in range(0, 8)), key=lambda p: p["tps_stream"])
    out["q9"] = dict(one_agent=one, one_agent_k0=point(hw, m9, 1, 0), agents32=point(hw, m9, 32, 3),
                     task=dse.task_cost(hw, m9, alpha=ALPHA, k=3),
                     shared_prefix={str(S): point(hw, m9, 32, 3, prefix=S) for S in (0, 2048, 4096, 6144)})
    # where the 32-agent verify step goes, by op kind (draft passes and CPU are the rest of the step)
    ops = decode_step_ops(m9, 8192, T=4, B=32, kvfmt=kvfmt(m9), head_wfmt=headfmt(m9))
    cat = collections.Counter()
    for o in ops:
        name = o.name.split(".", 1)[-1] if o.name.startswith("L") else o.name
        k = {"state": "Gated DeltaNet", "attn": "attention", "fgemm": "KV rotations"}.get(o.kind)
        if k is None:
            k = "LM head" if name == "lm_head" else ("weight GEMMs" if o.kind == "gemm" else "other vector ops")
        cat[k] += hw.op_time(o) * 1e3
    step = out["q9"]["agents32"]["step_ms"]
    cat["MTP drafts and CPU"] = step - sum(cat.values())
    out["q9"]["step_breakdown_ms"] = dict(cat)
    # the selected chip on each target model
    per = {}
    for key in ("qwen3.5-2b", "qwen3.5-4b", "qwen3-8b", "qwen3.5-9b", "gemma-4-12b"):
        m = MODELS[key]
        pts = dse.evaluate(hw, m, alpha=ALPHA)
        b1 = [p for p in pts if p["B"] == 1]
        fast = max(b1, key=lambda p: p["tps_stream"])
        nospec = min((p for p in b1 if p["k"] == 0), key=lambda p: p["usd_mtok"])
        many = min((p for p in pts if p["tps_stream"] >= 30), key=lambda p: p["usd_mtok"])
        tp, _ = prefill_time(hw, m, 0, 4096)
        gb = m.params_active_decode() * WEIGHT_BPW["q4"] / 8 / 1e9
        comm = min(usd_per_mtok(p.price_usd, scaled_tps(p, gb), p.power_w) for p in PLATFORMS)
        per[m.name] = dict(prefill_tps=4096 / tp, one=dict((k, fast[k]) for k in ("k", "tps_stream", "usd_mtok", "j_tok")),
                           many=dict((k, many[k]) for k in ("B", "k", "tps_stream", "usd_mtok", "j_tok")),
                           adv_spec=comm / (fast["usd_mtok"] * 1.5), adv_nospec=comm / (nospec["usd_mtok"] * 1.5))
    out["per_model"] = per
    # commercial devices on Qwen3.5-9B (retail, batch 1, no speculation)
    gb9 = m9.params_active_decode() * WEIGHT_BPW["q4"] / 8 / 1e9
    out["commercial_9b"] = [dict(name=p.name, price=p.price_usd, tps=scaled_tps(p, gb9), bw_gbs=p.bw_gbs, compute=p.compute,
                                 usd_mtok=usd_per_mtok(p.price_usd, scaled_tps(p, gb9), p.power_w)) for p in PLATFORMS]
    # measured reference devices on Qwen3.5-9B (model/bench): the cheapest setting at each number of agents
    meas = json.load(open(os.path.join(ROOT, "model/bench/data/summary.json")))
    out["measured_9b"] = {}
    for dev in ("RTX 4090 PC", "Mac mini M4 (16GB)"):
        best = {}
        for d in meas["devices"]:
            if d["device"] == dev and (d["B"] not in best or d["usd_mtok"] < best[d["B"]]["usd_mtok"]):
                best[d["B"]] = d
        out["measured_9b"][dev] = [best[b] for b in sorted(best)]
    out["sensitivity_9b"] = json.load(open(os.path.join(ROOT, "docs/results/study_qwen3.5-9b.json")))["sensitivity"]
    # clock: the same chip at 1.48 GHz (P&R v17 shortfall applied at N4)
    out["clock_148"] = point(chip(f_ghz=1.48), m9, 32, 3)
    json.dump(out, open(os.path.join(ROOT, "paper/report_numbers.json"), "w"), indent=1, default=float)
    print(json.dumps({k: out["q9"][k] for k in ("one_agent", "agents32", "task")}, indent=1, default=float))
    print(json.dumps(out["q9"]["step_breakdown_ms"], indent=1))
    for k, v in per.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("one", "many")},
              {a: round(b, 4) if isinstance(b, float) else b for a, b in v["one"].items()},
              {a: round(b, 4) if isinstance(b, float) else b for a, b in v["many"].items()})


if __name__ == "__main__":
    main()
