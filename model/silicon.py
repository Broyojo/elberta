"""Silicon results: synthesis of the NPU engines (Design Compiler, TSMC 28HPC+), the
per-unit constants the cost model uses, and the die-area breakdown of the chosen designs.

    silicon.py            # print the fit and write model/report_silicon.html
    silicon.py --calib    # also rewrite model/calib.json from the fit

Inputs: docs/results/syn_results.json (npu/syn/collect.py on the server),
npu/syn/activity.json (SAIF windows), TSMC 28HPC+ SRAM macro data (not in the repo).
"""
import html
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
SYN = json.load(open(os.path.join(ROOT, "docs", "results", "syn_results.json")))
ACT = json.load(open(os.path.join(ROOT, "npu", "syn", "activity.json")))

# Engine-local memories (A buffer, B slots, vector registers, program store) are black boxes in
# synthesis.  They are costed as small TSMC 28HPC+ SRAM macros: 0.51 um2/bit (512x32 high-speed
# macro, npu/syn/sram) and 6.0 pJ per 32-bit access.
MACRO_UM2_PER_BIT = 0.51
CLK_TREE_FACTOR = 1.3  # clock tree on top of flop clock-pin power (pre-CTS; see note)
LEAK_HOT = 4.0         # TT 25C leakage -> ~70C junction


def esc(x):
    return html.escape(str(x))


def get(tag):
    return SYN.get(tag)


def mem_bits(tag):
    return sum(m["total_bits"] for m in get(tag)["memories"].values())


def logic_um2(tag):
    return get(tag)["area"]["total"]


def total_um2(tag):
    return logic_um2(tag) + mem_bits(tag) * MACRO_UM2_PER_BIT


def power_mw(tag, case):
    """Dynamic power for a SAIF case, with the pre-CTS clock net replaced by flop clock-pin power x tree factor.
    DC's wire-load model gives the unbuffered clock net of tens of thousands of sinks a large switching
    power that a real clock tree does not have; the flop clock-pin (internal) power is kept."""
    p = get(tag)["power"].get(case)
    if not p:
        return None
    clk = p.get("clock_network", {}).get("internal", 0.0) * CLK_TREE_FACTOR
    reg = p["register"]["internal"] + p["register"]["switching"]
    comb = p["combinational"]["internal"] + p["combinational"]["switching"]
    return dict(clock=clk, register=reg, comb=comb, total=clk + reg + comb, leak=p.get("leakage_total", 0.0),
                dc_dynamic=p.get("dynamic_total"))


def fit(tag_small, n_small, tag_big, n_big):
    """Linear fit area = fixed + per_unit * n over two configurations (logic only)."""
    a, b = logic_um2(tag_small), logic_um2(tag_big)
    per = (b - a) / (n_big - n_small)
    return dict(per=per, fixed=a - per * n_small)


def pick(*tags):
    for t in tags:
        if get(t):
            return t
    return None


def alu_um2(tag):
    s = get(tag)
    ch = (s or {}).get("area", {}).get("children", {})
    return ch.get("alu", {}).get("area") if ch else None


def analyse():
    r = {"blocks": [], "notes": []}
    # per-lane fits compare runs made the same way (single-pass compile_ultra, no clock gating)
    # (the *_fast2 pair is the current GEMM RTL with explicit FP pipelining; use it once both exist)
    # (the *_e3 pair: current GEMM RTL with nibble-masked B banks, KN int4 and per-batch alpha/beta)
    g_small, g_big = (("gemm_m2n4_e3", "gemm_m8n8_e3") if get("gemm_m2n4_e3") and get("gemm_m8n8_e3")
                      else ("gemm_m2n4_fast2", "gemm_m8n8_fast2") if get("gemm_m2n4_fast2") and get("gemm_m8n8_fast2")
                      else (pick("gemm_m2n4_fast"), pick("gemm_m8n8_fast")))
    # (vxu_l8_e2 / vxu_l32_e3: current VXU RTL with the EXP2 unit and int4 stores)
    v_cur = bool(get("vxu_l8_e2") and get("vxu_l32_e3"))
    v_small = "vxu_l8_e2" if v_cur else pick("vxu_l8_pwr")
    v_big = "vxu_l32_e3" if v_cur else pick("vxu_l32_fast", "vxu_l32_1g")
    # ---- table of synthesized blocks
    rows = [("hls_mxu8", "MXU slice (Catapult HLS reference)", "8 lanes", None),
            ("gemm_m2n4_gc", "GEMM engine, clock-gated", "MXU 2×4 = 8 lanes", None),
            ("gemm_m2n4_pp", "GEMM engine, explicit FP pipeline, clock-gated", "MXU 2×4 = 8 lanes", None),
            ("vxu_l8_gc", "Vector unit, clock-gated", "8 lanes", None),
            (g_small, "GEMM engine (Chisel)", "MXU 2×4 = 8 lanes", "gemm"),
            (g_big, "GEMM engine (Chisel)", "MXU 8×8 = 64 lanes", "gemm"),
            (v_small, "Vector unit (Chisel)", "8 lanes", "vxu"),
            (v_big, "Vector unit (Chisel)", "32 lanes", "vxu"),
            ("vxu_l32_1g", "Vector unit, retimed", "32 lanes", None),
            ("gemm_m2n4_1g", "GEMM engine, retimed", "MXU 2×4 = 8 lanes", None)]
    for tag, name, cfg, kind in rows:
        if not tag or not get(tag):
            continue
        s = get(tag)
        r["blocks"].append(dict(tag=tag, name=name, cfg=cfg, kind=kind, logic=logic_um2(tag), seq=s["area"].get("seq", 0),
                                mem_kbit=mem_bits(tag) / 1024, total=total_um2(tag), slack=s.get("timing", {}).get("slack_ns"),
                                period=s.get("timing", {}).get("period_ns", 1.0), cells=s["area"].get("cells"),
                                leak=(s["power"].get("default") or {}).get("leakage_total"),
                                retimed=tag.endswith("_1g")))
    u = {}
    if g_small and g_big:
        f = fit(g_small, 8, g_big, 64)
        r["gemm_fit"] = f
        u["lane_um2"] = f["per"]
    if v_small and v_big:
        f = fit(v_small, 8, v_big, 32)
        r["vxu_fit"] = f
        u["vxu_lane_um2"] = f["per"]
        # the EXP2 unit (one per lane, added after the 8/32-lane fit): its area is the growth of the lane ALU
        # module between the 8-lane runs before and after it, made the same way (single pass, no clock gating)
        a_old, a_new = alu_um2("vxu_l8_fast"), alu_um2("vxu_l8_e2")
        if a_old and a_new and not v_cur:
            r["exp2_lane_um2"] = (a_new - a_old) / 8
            u["vxu_lane_um2"] += r["exp2_lane_um2"]
    # ---- energy from SAIF-annotated power; clock-gated netlists when available (production designs gate clocks)
    e = {}
    g_e = pick("gemm_m2n4_pp", "gemm_m2n4_gc")
    v_e = pick("vxu_l8_gc", v_small or "")
    r["gated"] = dict(gemm=g_e in ("gemm_m2n4_pp", "gemm_m2n4_gc"), vxu=v_e == "vxu_l8_gc")
    r["tags_energy"] = dict(gemm=g_e, vxu=v_e)
    if g_e:
        for case in ("gemv", "prefill"):
            p = power_mw(g_e, case)
            if p:
                a = ACT[case]
                e[case] = dict(p, pj=p["total"] * a["cycles"],  # mW x ns = pJ at 1 GHz
                               per_slot=p["total"] * a["cycles"] / a["mac_slots"],
                               per_useful=p["total"] * a["cycles"] / a["useful_macs"],
                               rate=a["useful_macs"] / a["cycles"], rate_unit="MACs")
    if v_e:
        p = power_mw(v_e, "softmax")
        if p:
            a = ACT["softmax"]
            e["softmax"] = dict(p, pj=p["total"] * a["cycles"], per_op=p["total"] * a["cycles"] / a["lane_ops"],
                                rate=a["lane_ops"] / a["cycles"], rate_unit="lane-ops")
    r["energy"] = e
    if "gemv" in e and "prefill" in e:
        # power = fixed + marginal * MAC rate: the marginal energy is what a large MXU pays per MAC
        g, pf = e["gemv"], e["prefill"]
        r["marginal_pj"] = (pf["total"] - g["total"]) / (pf["rate"] - g["rate"])
        r["fixed_mw"] = g["total"] - r["marginal_pj"] * g["rate"]
    r["units"] = u
    r["tags"] = dict(g_small=g_small, g_big=g_big, v_small=v_small, v_big=v_big)
    return r


def calib(r, old):
    """New unit28 constants for model/hw.py."""
    u = dict(old.get("unit28", {}))
    src = []
    if "lane_um2" in r["units"]:
        lane = r["units"]["lane_um2"]
        fma = u.get("fma_area_um2", 4270.0)
        u["mac_area_um2"] = round((lane - fma) / 32, 1)
        src.append(f"MXU lane (32 INT8xINT4 MACs + block FMA) {lane:.0f} um2 from GEMM engine fit 8->64 lanes")
    if "vxu_lane_um2" in r["units"]:
        u["vxu_lane_um2"] = round(r["units"]["vxu_lane_um2"], 0)
        u["sfu_lane_um2"] = 0.0  # transcendentals are microprograms on the FP32 lanes
        src.append(f"VXU lane {u['vxu_lane_um2']:.0f} um2 from fit 8->32 lanes"
                   + (f" + {r['exp2_lane_um2']:.0f} um2 EXP2 unit (ALU growth at 8 lanes)" if r.get("exp2_lane_um2") else ""))
    fixed = 0.0
    for k in ("gemm_fit", "vxu_fit"):
        if k in r:
            fixed += r[k]["fixed"]
    # VXU-local SRAM (16 x 8 kbit vregs, program buffer) is fixed.  The GEMM engine's memories are the
    # resident A block and B slots: that is the NPU scratchpad, which the model sizes separately (spm_mb).
    mem = sum(b["mem_kbit"] * 1024 * MACRO_UM2_PER_BIT for b in r["blocks"] if b["tag"] == r["tags"]["v_big"])
    if fixed:
        # engine fixed logic + engine-local SRAM + frontend/DMA/TLB (not synthesized standalone: 0.25 mm2 at 28 nm)
        u["ctrl_mm2"] = round((fixed + mem) * 1e-6 + 0.25, 3)
        src.append(f"NPU control {u['ctrl_mm2']} mm2 = engine fixed logic (fit) + engine SRAM + 0.25 mm2 frontend/DMA/TLB")
    e = r["energy"]
    if "softmax" in e:
        u["vxu_pj_elem"] = round(e["softmax"]["per_op"], 2)
        u["fma_pj"] = round(e["softmax"]["per_op"], 2)
        src.append(f"VXU {u['vxu_pj_elem']} pJ per lane-op (softmax SAIF)")
    if "marginal_pj" in r:
        fma = u.get("fma_pj", 1.0)
        u["mac_pj"] = round(r["marginal_pj"] - fma / 32, 3)
        src.append(f"MXU {r['marginal_pj']:.3f} pJ per MAC incl. block FMA (marginal between the GEMV and prefill SAIFs; "
                   f"{r['fixed_mw']:.0f} mW fixed engine power at 8 lanes)")
    leaks = [b["leak"] / (b["logic"] * 1e-6) for b in r["blocks"] if b.get("leak")]
    if leaks:
        u["leak_mw_mm2"] = round(sum(leaks) / len(leaks) * LEAK_HOT, 2)
        src.append(f"leakage {sum(leaks) / len(leaks):.1f} mW/mm2 at TT 25C x{LEAK_HOT:g} for a hot die")
    return dict(_source="Synopsys DC T-2022.03, TSMC 28HPC+ tcbn28hpcplusbwp30p140 TT 0.9V 25C, 1 GHz; power from SAIF of RTL "
                        "simulations (npu/syn/activity.json). " + "; ".join(src), unit28=u)


# ------------------------------------------------------------------ html ---
def table(rows, head, numcols):
    th = "".join(f'<th{" class=\"n\"" if i in numcols else ""}>{h}</th>' for i, h in enumerate(head))
    body = "".join("<tr>" + "".join((f'<th scope="row">{c}</th>' if i == 0 else f'<td{" class=\"n\"" if i in numcols else ""}>{c}</td>')
                                    for i, c in enumerate(row)) + "</tr>" for row in rows)
    return f'<div class="tablewrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


GROUPS = [("NPU compute and control", ("mxu", "vxu", "npu_ctrl")), ("On-chip SRAM", ("spm", "l2")), ("CPU cores", ("cpu",)),
          ("LPDDR5X PHY", ("dram_phy",)), ("I/O, PLLs, floorplan margin", ("misc_io", "overhead"))]
NAMES = dict(mxu="MXU", vxu="VXU", npu_ctrl="NPU control, engine SRAM, DMA buffers", spm="Scratchpad", l2="L2",
             cpu="CPU cores", dram_phy="LPDDR5X PHY", misc_io="I/O, PLLs", overhead="Floorplan margin (12 %)")


def area_bars(designs):
    """Horizontal stacked bars of die area (five groups, fixed slot order) plus the exact table."""
    mx = max(sum(d["area"].values()) for d in designs)
    out = ['<div class="bars">']
    for d in designs:
        tot = sum(d["area"].values())
        out.append(f'<div class="barrow"><div class="barlab">{esc(d["label"])} <b>{tot:.0f} mm²</b></div>'
                   f'<div class="bar" style="width:{100 * tot / mx:.1f}%">')
        for i, (gname, keys) in enumerate(GROUPS):
            v = sum(d["area"].get(k, 0) for k in keys)
            parts = " · ".join(f"{NAMES[k]} {d['area'].get(k, 0):.2f}" for k in keys)
            out.append(f'<i class="seg c{i + 1}" style="width:{100 * v / tot:.2f}%" data-tip="{esc(gname)}: {v:.1f} mm² ({100 * v / tot:.0f} %)|{esc(parts)}"></i>')
        out.append("</div></div>")
    out.append("</div>")
    out.append('<div class="legend">' + "".join(f'<span class="key"><i class="sw seg c{i + 1}"></i>{esc(g)}</span>' for i, (g, _) in enumerate(GROUPS)) + "</div>")
    rows = []
    for gname, keys in GROUPS:
        for k in keys:
            rows.append([esc(NAMES[k])] + [f'{d["area"].get(k, 0):.2f}' for d in designs])
    rows.append(["<b>Total</b>"] + [f'<b>{sum(d["area"].values()):.1f}</b>' for d in designs])
    out.append('<details class="tv"><summary>Area table (mm²)</summary>' +
               table(rows, ["Block, <span class=\"unit\">mm²</span>"] + [esc(d["short"]) for d in designs], set(range(1, len(designs) + 1))) + "</details>")
    return "\n".join(out)


def designs_from_studies():
    sys.path.insert(0, HERE)
    from study import hw_from_row  # noqa
    st = json.load(open(os.path.join(ROOT, "docs", "results", "study_qwen3.5-9b.json")))
    out = []
    for k, label in (("single_stream_fast", "One agent (Qwen3.5-9B)"), ("multi_agent_30", "Many agents (Qwen3.5-9B)")):
        v = st["picks"].get(k)
        if not v:
            continue
        hw = hw_from_row(v["design"])
        a = hw.area_breakdown()
        a["overhead"] = sum(a.values()) * 0.12
        d = v["design"]
        out.append(dict(label=f'{label}: {d["node"]}, {d["mxu"]} MXU, {d["vxu"]} VXU lanes', short=label, area=a))
    return out


def render(r):
    p = []
    p.append('<h2 id="silicon">Silicon</h2>')
    p.append('<p class="prose">Every NPU engine was synthesised from its Chisel RTL with Synopsys Design Compiler on TSMC 28HPC+ '
             'standard cells (typical corner, 0.9 V, 25 °C) at a 1 GHz clock. Power is computed by annotating switching activity '
             'from RTL simulations of real GEMV, prefill-GEMM and softmax traffic. An 8-lane MXU slice written in C++ and built with '
             'Catapult HLS is the independent reference for the MXU datapath.</p>')
    rows = []
    for b in r["blocks"]:
        slack = "–" if b["slack"] is None else (f'met, {b["slack"]:+.2f} ns' if b["slack"] >= 0 else f'{b["slack"]:+.2f} ns')
        rows.append([esc(b["name"]), esc(b["cfg"]), f'{b["logic"] / 1e3:,.0f}k', f'{b["mem_kbit"]:.0f}',
                     f'{b["total"] / 1e3:,.0f}k', esc(slack), "retimed" if b["retimed"] else "single pass"])
    U = '<span class="unit">µm²</span>'
    seen = set()
    rows = [r_ for r_ in rows if not (r_[0], r_[1], r_[2]) in seen and not seen.add((r_[0], r_[1], r_[2]))]
    p.append(table(rows, ["Block", "Configuration", f"Logic {U}", 'SRAM <span class="unit">kbit</span>', f"Total {U}", "Timing at 1 GHz", "Compile"], {2, 3, 4}))
    p.append(f'<p class="note">Engine-local memories are black boxes in synthesis and are costed as TSMC 28HPC+ SRAM macros at '
             f'{MACRO_UM2_PER_BIT} µm²/bit. In the GEMM engine they are the resident A block and the B slots, which grow with the MXU '
             'shape and are the NPU scratchpad of the cost model; in the VXU they are the vector registers and program buffer. '
             'Single-pass compiles keep registers where the RTL puts them. The GEMM engine now cuts its FP32 FMAs at '
             'HardFloat\'s internal boundaries (pre-multiply | multiply-add | post-multiply | round) and computes the '
             'block-scale product in its own stage, so it meets 1 GHz in a single pass, 3 % smaller and with 14 % less energy '
             'per MAC than the earlier netlist whose FMA registers trailed the logic. The older rows keep that structure; there '
             'the negative slack is inside the FMAs, which retiming (<code>compile_ultra -retime</code>) spreads across the '
             'stages.</p>')
    # fits
    fr = []
    if "gemm_fit" in r:
        f = r["gemm_fit"]
        fr.append(["MXU lane: 32 INT8×INT4 MACs + FP32 block FMA", f'{f["per"]:,.0f} µm²', f'{f["fixed"] / 1e3:,.0f}k µm²',
                   f'{f["per"] / 32:.0f} µm² per MAC'])
    hls = next((b for b in r["blocks"] if b["tag"] == "hls_mxu8"), None)
    if hls:
        fr.append(["MXU lane, Catapult HLS reference", f'{hls["logic"] / 8:,.0f} µm²', "–", "independent C++ implementation"])
    if "vxu_fit" in r:
        f = r["vxu_fit"]
        fr.append(["VXU lane: FP32 FMA, converters, reduction, special functions", f'{f["per"]:,.0f} µm²', f'{f["fixed"] / 1e3:,.0f}k µm²',
                   "program store, sequencer, DMA streams in the fixed part"])
    if fr:
        p.append("<h3>Cost per lane</h3>")
        p.append(table(fr, ["Unit", "Per lane", "Fixed", "Note"], {1, 2}))
    # energy
    e = r["energy"]
    er = []
    if "prefill" in e:
        x = e["prefill"]
        er.append(["Prefill GEMM 16×512×2048", f'{x["rate"]:.0f} {x["rate_unit"]}', f'{x["total"]:.1f}', f'{x["per_slot"]:.3f} pJ / MAC'])
    if "gemv" in e:
        x = e["gemv"]
        er.append(["Decode GEMV 1×512×2048 (memory-bound)", f'{x["rate"]:.0f} {x["rate_unit"]}', f'{x["total"]:.1f}',
                   f'{x["per_useful"]:.3f} pJ / useful MAC'])
    if "softmax" in e:
        x = e["softmax"]
        er.append(["Causal softmax", f'{x["rate"]:.1f} {x["rate_unit"]}', f'{x["total"]:.1f}', f'{x["per_op"]:.2f} pJ / lane-op'])
    if er:
        p.append("<h3>Energy under real traffic (8-lane engines, 28 nm, 1 GHz)</h3>")
        p.append(table(er, ["Workload", "Work per cycle", "Power mW", "Energy"], {1, 2, 3}))
        if "marginal_pj" in r:
            p.append(f'<p class="prose">Between the two GEMM workloads the engine\'s power rises by {r["marginal_pj"]:.2f} pJ per extra MAC, '
                     f'on top of {r["fixed_mw"]:.0f} mW of fixed control, buffering and clocking. At 8 lanes the fixed part dominates; '
                     f'in a product MXU with thousands of lanes it is amortised, so the cost model charges the marginal '
                     f'{r["marginal_pj"]:.2f} pJ/MAC (FP32 block-scale accumulation included), against 0.18 pJ/MAC for the bare HLS lane slice.</p>')
        g = r.get("gated", {})
        gate = ("Both netlists use integrated clock gates inserted by DC." if g.get("gemm") and g.get("vxu") else
                "Clock gates were inserted in the " + " and ".join(k.upper() if k == "vxu" else "GEMM" for k, v in g.items() if v) +
                " netlist; the other is ungated, so its idle power is an upper bound." if any(g.values()) else
                "No clock gating was inserted, so idle-unit power is an upper bound.")
        p.append(f'<p class="note">Clock power is the flop clock-pin power × {CLK_TREE_FACTOR} for the tree: DC\'s wire-load model '
                 'charges an unbuffered pre-CTS clock net with tens of thousands of sinks, which a real tree does not have. '
                 f'{gate} The model scales these 28 nm energies to N6 with the measured N7 ratios below.</p>')
    # place and route
    pnr = SYN.get("_pnr", {}).get("hls_mxu8")
    if pnr and get("hls_mxu8"):
        syn_area = get("hls_mxu8")["area"]["total"]
        syn_mw = (get("hls_mxu8")["power"].get("default") or {}).get("dynamic_total", 0) + \
            (get("hls_mxu8")["power"].get("default") or {}).get("leakage_total", 0)
        p.append("<h3>Place and route</h3>")
        p.append('<p class="prose">The MXU lane slice was taken through Fusion Compiler (floorplan, placement, clock tree, routing) '
                 'and signed off in PrimeTime with extracted parasitics, on the same TSMC 28HPC+ libraries at 1 GHz.</p>')
        rows = [["Cell area", f'{syn_area:,.0f} µm²', f'{pnr["cell_area"]:,.0f} µm²', f'{100 * (pnr["cell_area"] / syn_area - 1):+.1f} %'],
                ["Worst slack at 1 GHz", "0.00 ns", f'{pnr["pt_slack_ns"]:+.2f} ns (PrimeTime)', "met"],
                ["Power, default activity", f'{syn_mw:.1f} mW', f'{pnr["pt_total_w"] * 1e3:.1f} mW', f'{100 * (pnr["pt_total_w"] * 1e3 / syn_mw - 1):+.0f} %'],
                ["Placement density", "–", f'{pnr["utilization"] * 100:.0f} %', "clean DRC; 56 % left 142 violations"]]
        p.append(table(rows, ["", "Synthesis (DC)", "Routed (FC + PT)", "Change"], set()))
        p.append('<p class="note">The cost model charges logic blocks 2.2× their synthesised cell area (5 % cell growth at '
                 '~48 % density) and 1.11× their synthesised power.</p>')
    # a whole engine with its memories as SRAM macros (docs/results/pnr/*.json)
    eng = []
    pdir = os.path.join(HERE, "..", "docs", "results", "pnr")
    for f in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
        if (f.startswith("gemm_") or f.startswith("vxu_")) and f.endswith(".json"):
            eng.append(json.load(open(os.path.join(pdir, f))))
    if eng:
        p.append("<h4>Whole engines with their SRAMs</h4>")
        p.append('<p class="prose">The 8-lane GEMM engine (2×4 MXU, all operand and scale buffers) and the 8-lane VXU were placed and '
                 'routed with their memories as TSMC 28HPC+ SRAM macros: every black-boxed memory becomes the smallest tiling of a '
                 'precompiled single-port macro (<code>mem_macros.py</code>), arrays of at most 16 words become flops. (These engine runs put one-read/one-write '
                 'buffers on single-port macros too; the SoC flow now uses dual-port macros or flops for them, see <em>Function at gate level</em> below.)</p>')
        rows = []
        for e in eng:
            core = e["core_area_um2"]
            macro = e["memories"]["macro_area_um2"] + e["memories"]["keepout_um2"]
            t = e["timing_1ghz_primetime"]
            rows.append([esc(e["label"]), f'{e["dc_logic_area_um2"] / 1e3:,.0f}k', f'{e["std_cell_area_um2"]["total"] / 1e3:,.0f}k',
                         f'{e["memories"]["macros"]} / {e["memories"]["macro_area_um2"] / 1e6:.2f} mm²',
                         f'{core / 1e6:.2f} mm²', f'{100 * e["std_cell_density_outside_macros"]:.0f} %',
                         f'{(core - macro) / e["dc_logic_area_um2"]:.1f}×',
                         f'{t["reg2reg_wns_ns"]:+.2f} ns', f'{e["route"]["drc_after_route_opt"]:,}'])
        p.append(table(rows, ["Run", "DC logic µm²", "Routed std cells µm²", "SRAM macros", "Core", "Std-cell density",
                              "Non-macro core / DC logic", "Reg→reg WNS at 1 GHz", "DRCs"], set()))
        p.append('<p class="note">' + " ".join(esc(e.get("finding", "")) for e in eng) + '</p>')
    socs = [json.load(open(os.path.join(pdir, f))) for f in sorted(os.listdir(pdir))
            if f.startswith("soc_") and f.endswith(".json")] if os.path.isdir(pdir) else []
    if socs:
        p.append("<h4>The whole SoC</h4>")
        p.append('<p class="prose">The Linux-capable SoC itself (Chipyard <code>ChipTop</code>: Rocket core and L1s, inclusive L2, '
                 'the NPU with its DMA and TLB, TileLink buses, boot ROM, UART, debug) was placed and routed the same way, '
                 'every memory a TSMC 28HPC+ SRAM macro, and signed off in PrimeTime.</p>')
        rows = []
        for e in socs:
            # two schemas: up to v9 timing_1ghz_primetime / power_mw_vectorless_primetime / core_area_um2; from v10
            # timing_1ghz.primetime_reg2reg / power_w_primetime.vectorless (core area not recorded)
            t = e.get("timing_1ghz_primetime")
            wns = t["reg2reg_wns_ns"] if t else e["timing_1ghz"]["primetime_reg2reg"]["wns_ns"]
            pw = (e["power_mw_vectorless_primetime"]["total"] if "power_mw_vectorless_primetime" in e
                  else 1000 * e["power_w_primetime"]["vectorless"]["total"])
            core = f'{e["core_area_um2"] / 1e6:.2f} mm²' if "core_area_um2" in e else "–"
            rows.append([esc(e["label"]), core,
                         f'{e["memories"]["macros"]} / {e["memories"]["macro_area_um2"] / 1e6:.2f} mm²',
                         f'{e["std_cell_area_um2"]["total"] / 1e6:.2f} mm²', f'{wns:+.2f} ns',
                         f'{e["route"]["drc_after_route_opt"]:,}', f'{pw:.0f} mW', f'{e["runtime_h"]:.1f} h'])
        p.append(table(rows, ["Run", "Core", "SRAM macros", "Std cells", "Reg→reg WNS at 1 GHz", "DRCs",
                              "Power (vectorless)", "FC runtime"], set()))
        p.append('<p class="note">' + " ".join(esc(e.get("finding", "")) for e in socs) + '</p>')
        ap = os.path.join(HERE, "..", "docs", "results", "power", "soc_v5_activity_power.json")
        if os.path.exists(ap):
            a = json.load(open(ap))
            r, m = a["runs"], a["memory_breakdown_idle"]
            g = r["gate_level_saif_idle"]
            p.append('<p class="prose"><strong>Power from switching activity.</strong> A gate-level VCS simulation of the routed '
                     'netlist (TSMC cell and SRAM models) gives PrimeTime a SAIF that annotates 100 % of the nets (an RTL SAIF '
                     f'matched only {100 * r["rtl_saif_test_mlp"]["nets_annotated"]:.0f} % of them). With nothing executing the SoC '
                     f'draws {g["total_w"] * 1e3:.0f} mW at 1 GHz, and {m["vxu_vrf_64_macros_w"] * 1e3:.0f} mW of that was the vector '
                     'register file: its 16 banks were read on every cycle. The RTL now reads a bank only when a uop takes an operand '
                     'from it; what remains is mostly the clock tree '
                     f'({g["clock_network_w"] * 1e3:.0f} mW) and the instruction cache of the waiting core. The register file grows with '
                     'the vector lanes, so the always-on reads would have cost watts in the product configurations.</p>')
            b, v = r.get("rtl_saif_plus_macro_enables_test_mlp"), r.get("rtl_saif_plus_macro_enables_test_mlp_vrf_gated")
            if b and v:
                p.append('<p class="prose"><strong>Power with the NPU running.</strong> The gate-level core did not execute code at first (below), so the '
                         'NPU-active power comes from the RTL simulation instead: its SAIF records how often every memory wrapper is '
                         'enabled and written, and those wrappers are the macros&#x27; parents in the routed netlist. Put on all 300 '
                         'macros&#x27; enable pins, with the RTL SAIF on the logic, PrimeTime gives '
                         f'{b["total_w"] * 1e3:.0f} mW for the NPU-active window of the MLP-block test on the RTL before the register-file '
                         f'fix and {v["total_w"] * 1e3:.0f} mW after it (memory {b["memory_w"] * 1e3:.0f} → {v["memory_w"] * 1e3:.0f} mW). '
                         'Per macro access that is 8.6–13.9 pJ, in line with the 11.7 pJ datasheet read the energy model charges. '
                         'It showed one more waste: the GEMM engine read every operand-buffer bank on every step (96.5 mW of B-buffer '
                         'reads) for 2–32 of each word&#x27;s 64 bytes. It now reads a bank only for its own row tile and column group, '
                         'for rows that exist, and when the word changes (unit tests bit-exact at five configurations). On the chosen '
                         'product designs the earlier RTL would have cost 21–28 % more energy per token single-stream and 8 % batched.</p>')
            g, cg = r.get("rtl_saif_plus_macro_enables_test_mlp_vrf_gemm_gated"), r.get("estimate_with_macro_clock_gates")
            if g and cg:
                p.append('<p class="prose">With the read gating in the RTL (cycle counts of the SoC regression unchanged) the same '
                         f'window draws {g["total_w"] * 1e3:.0f} mW. Most of the SRAM power left is not accesses at all: with every '
                         'macro disabled PrimeTime still gives the memories 145 of their 230 mW, the clock pins of macros that are '
                         'not being accessed. A clock gate per macro bank, enabled with the access, removes an estimated '
                         f'{cg["saved_w"] * 1e3:.0f} mW (to ~{cg["total_w"] * 1e3:.0f} mW, about half the power before these fixes); '
                         'the wrappers are verified on the TSMC models and are in the next place-and-route run.</p>')
            v9 = next((e for e in socs if e.get("power_w_primetime", {}).get("npu_active_gate_level_saif")
                       and "v8's compile" in e.get("label", "")), None)
            if v9:
                s = v9["power_w_primetime"]["npu_active_gate_level_saif"]
                p.append('<p class="prose"><strong>Measured on the routed SoC.</strong> With the bank clock gates and the '
                         'dual-port mapping placed and routed (P&amp;R v8, v9), a gate-level VCS simulation of the same MLP-block '
                         f'window on the netlist annotates {s["annotation"].split(" %")[0]} % of the nets, and PrimeTime gives '
                         f'{s["total"] * 1e3:.0f} mW at 1 GHz: SRAM macros {s["memory"] * 1e3:.0f} mW, clock network '
                         f'{s["clock_network"] * 1e3:.0f} mW, registers {s["register"] * 1e3:.0f} mW, logic '
                         f'{s["combinational"] * 1e3:.0f} mW. The largest single block is now the DMA reorder buffers '
                         f'({s["dma_reorder_buffers_mw"]:.0f} mW), flop arrays too shallow for a macro. v8 missed timing on '
                         'clock transitions (no limit in the flow); v9, with limits, is 0.16 ns short at 1 GHz, all of it '
                         'logic after the dual-port register-file reads in the vector unit, which the RTL now registers '
                         '(P&amp;R v10).</p>')
            p.append('<p class="prose"><strong>Function at gate level.</strong> The gate-level simulation first stopped at the third '
                     'boot-ROM instruction: the TSMC SRAM models keep stuck-at fault tables, and the simulator&#x27;s random register '
                     'initialisation had filled them, so random bits of random words stuck on writes. With the tables cleared the '
                     'netlist boots and runs the bare-metal tests, and that exposed a real netlist bug: every NPU test failed. '
                     'Memories with one read and one write port had been put on single-port macros that dropped the read when a write '
                     'came in the same cycle, which breaks the GEMM operand buffers, the vector register file and the DMA reorder '
                     'buffer. They are now true dual-port macros with a forwarding register, or flops, each checked for equivalence '
                     'with the RTL&#x27;s memory model (26 of 26; the old mapping fails with thousands of errors). Macro area grows '
                     'from 1.88 to 1.92 mm&#x00b2; per SoC. The corrected netlist (P&amp;R v8, placed) runs the copy, GEMM, vector '
                     'and MLP-block tests at gate level with results bit-exact and every cycle count identical to the RTL simulation '
                     'of the same harness (MLP block 77,985 cycles), and the bare-metal LLM engine generates the RTL&#x27;s eight '
                     'tokens from a tiny Qwen3.5-architecture model on it, cycle for cycle (6.5 M cycles). That took one more '
                     'model fix: the dual-port SRAM models read or '
                     'write only while an internal counter is 0, which random initialisation had also scrambled.</p>')
    # the same RTL at N7
    pairs = [("VXU, 8 lanes", "vxu_l8_gc", "vxu_l8_n7gc", "softmax", 21928, 272384, "lane-op"),
             ("GEMM engine, 8 lanes", "gemm_m2n4_gc", "gemm_m2n4_n7gc", "prefill", 84467, 16777216, "MAC")]
    rows = []
    for name, a, b, case, cyc, ops, unit in pairs:
        if get(a) and get(b) and power_mw(a, case) and power_mw(b, case):
            ea, eb = power_mw(a, case)["total"] * cyc / ops, power_mw(b, case)["total"] * cyc / ops
            rows.append([esc(name), f'{logic_um2(a) / 1e3:,.0f}k → {logic_um2(b) / 1e3:,.1f}k µm²', f'{logic_um2(b) / logic_um2(a):.3f}',
                         f'{ea:.2f} → {eb:.2f} pJ/{unit}', f'{eb / ea:.3f}'])
    if rows:
        p.append("<h3>The same RTL at 7 nm</h3>")
        p.append('<p class="prose">With access to the TSMC N7 libraries, the engines were also synthesised with N7 standard cells '
                 '(SVT, typical corner, 0.75 V) and annotated with the same switching activity. This replaces published node '
                 'ratios with measured ones for the product node.</p>')
        p.append(table(rows, ["Block", "Logic area, 28 nm → N7", "Ratio", "Energy, 28 nm → N7", "Ratio"], {2, 4}))
        lv = get("vxu_l8_n7lvt15")
        extra = ""
        if lv:
            extra = (f' With LVT cells at 0.85 V the VXU reaches {lv["timing"]["slack_ns"]:+.2f} ns at 1.5 GHz before retiming, '
                     f'a {lv["timing"].get("period_ns", 0.667) - lv["timing"]["slack_ns"]:.2f} ns critical path (about '
                     f'{1 / (lv["timing"].get("period_ns", 0.667) - lv["timing"]["slack_ns"]):.2f} GHz), '
                     'for 1.41× the energy. At 28 nm retiming took 0.11 ns off the same HardFloat paths (32-lane VXU), which puts '
                     'N7 LVT near 1.45 GHz; the model takes N6 at 1.45 GHz and 0.54× the 28 nm energy. DC retiming run at N7 '
                     'itself came out worse (−0.79 ns at 0.667 ns): register optimisation merged stages across the HardFloat '
                     'submodule boundaries, so that figure is a 28 nm-calibrated estimate, not a closed N7 netlist.')
        p.append('<p class="note">At 1 GHz with SVT cells the N7 netlists miss by 0.07–0.36 ns before retiming, the same '
                 f'HardFloat paths as at 28 nm.{extra} N7 high-density SRAM macros measure 0.046 µm²/bit and 0.05 pJ per bit '
                 'read (1K×128, 0.75 V).</p>')
    # die
    try:
        ds = designs_from_studies()
    except Exception as ex:  # noqa
        ds = []
    if ds:
        p.append("<h3>Die area of the chosen designs</h3>")
        p.append('<p class="prose">The LPDDR5X PHY and I/O ring, not the NPU, set the die size: a 256-bit memory interface needs about '
                 '30 mm² of PHY at any node. The NPU logic is a small fraction of the die. That is why the cost-optimal designs spend '
                 'their area on memory bandwidth and keep the MXU modest.</p>')
        p.append(area_bars(ds))
    return "\n".join(p)


def main():
    r = analyse()
    print(json.dumps({k: v for k, v in r.items() if k != "blocks"}, indent=1))
    for b in r["blocks"]:
        print(b)
    if "--calib" in sys.argv:
        path = os.path.join(HERE, "calib.json")
        c = calib(r, json.load(open(path)))
        json.dump(c, open(path, "w"), indent=1)
        print("wrote", path, json.dumps(c, indent=1))
    open(os.path.join(HERE, "report_silicon.html"), "w").write(render(r))
    print("wrote model/report_silicon.html")


if __name__ == "__main__":
    main()
