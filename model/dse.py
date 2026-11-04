"""Design-space exploration: sweep SoC configurations x operating points and
extract the cost / latency / throughput Pareto frontiers.

Metrics (per design point, per model):
  tok/s/stream   decode speed seen by one agent (latency axis)
  tok/s total    aggregate throughput (B streams)
  $/Mtok         (amortised capex + electricity) per million generated tokens
  J/tok          energy per generated token (incl. static power)
  $/task         cost of a representative agentic episode (prefill + decode)
"""
import argparse
import itertools
import json
import math
import os
from dataclasses import asdict, replace

from hw import ELEC_USD_PER_KWH, HWConfig, NODES, UNIT28, run_ops
from workloads import KV_BYTES, MODELS, WEIGHT_BPW, decode_step_ops, drafter_ops, mtp_draft_ops, prefill_chunk_ops

LIFETIME_S = 3 * 365 * 24 * 3600
OS_GB = 2.5              # Linux + agent runtime + tools working set
CPU_STEP_S = 0.25e-3     # sampling / scheduling per step on the CPU cluster

# Agentic episode: cached system+tool prompt, then turns of (tool output in, reasoning+call out)
TASK = dict(sys_ctx=6000, turns=15, in_tok=800, out_tok=250)
# KV-cache storage format: "q8" (INT8, per-32 fp16 scales) by default; "q4" feeds the MXU's INT8xINT4 path directly
NUMERICS = dict(kvfmt=None, headfmt=None)  # None: the model's deployed KV-cache (KVFMT) / LM-head (HEADFMT) format
# INT4 KV (Hadamard-rotated, npu-llm --kv int4) where it is validated: Qwen3.5-9B wikitext at 2k and 8k tokens,
# GSM8K (eval/reports/quality.md) and the FPGA board (docs/fpga.md); Qwen3.5-4B wikitext at 2k (+0.25 %, the same
# npu-llm path). INT8 elsewhere (the 2B is borderline with INT8 KV already)
KVFMT = {"Qwen3.5-9B": "q4r", "Qwen3.5-4B": "q4r"}


def kvfmt(m):
    return NUMERICS["kvfmt"] or KVFMT.get(m.name, "q8")
# LM head formats validated in the engine: Qwen3.5-9B with GPTQ Q4 weights and a GPTQ Q4 head keeps 87.6 % top-1 /
# KL 0.075 / ppl +6.0 % vs fp32 over 2.2k long-context decode positions (Q8 head 88.5 % / 0.072 / +5.8 %);
# sw/npu_llm/reports/validation.md.  Other models keep the Q8 head.
HEADFMT = {"Qwen3.5-9B": "q4"}


def headfmt(m):
    return NUMERICS["headfmt"] or HEADFMT.get(m.name, "q8")


def mem_needed_gb(m, ctx, B, wfmt="q4"):
    w = m.params_total() * WEIGHT_BPW[wfmt] / 8 / 1e9
    kv = 0.0
    for t in m.layer_types:
        if t == "full":
            nkv, hd = (m.g_kv, m.g_head_dim) if m.g_heads else (m.n_kv, m.head_dim)
            kv += ctx * nkv * hd * (1 if m.k_eq_v else 2) * KV_BYTES[kvfmt(m)]
        elif t == "sliding":
            kv += min(ctx, m.sliding_window) * m.n_kv * m.head_dim * 2 * KV_BYTES[kvfmt(m)]
        elif t == "linear":
            kv += m.la_v_heads * m.la_dk * m.la_dv * m.la_state_bytes
    return w + B * kv / 1e9 + OS_GB


def spec_expected(alpha, k):
    return (1 - alpha ** (k + 1)) / (1 - alpha) if alpha < 1 else k + 1


# Measured acceptance (eval/reports/acceptance.json): effective i.i.d. alpha per draft length k, which falls
# with k as later drafts condition on earlier ones.  Beyond the measured k the trend is extrapolated linearly.
# Drafting with the truncated 32k-vocab head keeps 89 % of the speculative gain (sw/npu_llm, Qwen3.5-9B
# MTP k=3: 3.08 tokens/step with the full head, 2.85 with 32k rows).
TRUNC_HEAD_GAIN = 0.89
# MTP drafting attention window (npu-llm --mtp-window), 0 = the whole context; its acceptance cost on the speculative gain
# (eval/reports/mtp_window_qwen3.5-9b.json: SWE-agent sequences, the domain that loses, -2.2 % tokens/step at W = 2048)
MTP_WINDOW = 2048
MTP_WINDOW_GAIN = 0.978
_ACC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "reports", "acceptance.json")
ACCEPT = {}
if os.path.exists(_ACC_PATH):
    for key, v in json.load(open(_ACC_PATH)).items():
        if isinstance(v, dict) and key in MODELS and v.get("alpha_eff_by_k"):
            ACCEPT[MODELS[key].name] = {int(k): a for k, a in v["alpha_eff_by_k"].items()}


def alpha_at(m, k, alpha):
    tab = ACCEPT.get(m.name)
    if not tab or k == 0:
        return alpha
    if k in tab:
        return tab[k]
    ks = sorted(tab)
    k1, k2 = ks[-2], ks[-1]
    slope = (tab[k2] - tab[k1]) / (k2 - k1)
    return max(0.3, tab[k2] + slope * (k - k2))


def tokens_per_step(m, k, alpha, truncated_head=True):
    e = spec_expected(alpha_at(m, k, alpha), k)
    if k > 0 and m.mtp_layers and MTP_WINDOW:
        e = 1 + (e - 1) * MTP_WINDOW_GAIN
    return 1 + (e - 1) * TRUNC_HEAD_GAIN if (truncated_head and k > 0 and m.mtp_layers) else e


def decode_point(hw, m, ctx, B, k, alpha, draft_vocab=32768, prefix=0):
    """One speculative step: k MTP drafts (truncated-vocab head) + verify k+1."""
    t = e = 0.0
    if k > 0 and m.mtp_layers:
        for j in range(k):  # the first draft's MTP pass covers the k + 1 verified rows of every sequence
            dctx = min(ctx, MTP_WINDOW) if MTP_WINDOW else ctx  # npu-llm --mtp-window: drafting attends to the last W
            dt, de = run_ops(hw, mtp_draft_ops(m, dctx, B=B, draft_vocab=draft_vocab, kvfmt=kvfmt(m),
                                               T=k + 1 if j == 0 else 1))
            t += dt + CPU_STEP_S * 0.3
            e += de
    elif k > 0 and m.draft_params:
        for _ in range(k):
            dt, de = run_ops(hw, drafter_ops(m, B=B))
            t += dt + CPU_STEP_S * 0.3
            e += de
    elif k > 0:
        return None
    vt, ve = run_ops(hw, decode_step_ops(m, ctx, T=k + 1, B=B, kvfmt=kvfmt(m), head_wfmt=headfmt(m), prefix=prefix))
    t += vt + CPU_STEP_S
    e += ve
    toks = B * tokens_per_step(m, k, alpha)
    p_static = hw.static_w() + hw.cpu_cores * UNIT28["cpu_active_mw"] * 1e-3 * 0.5
    e += p_static * t
    return t, e, toks


def prefill_time(hw, m, ctx, n):
    t = e = 0.0
    chunk = 512
    done = 0
    while done < n:
        c = min(chunk, n - done)
        dt, de = run_ops(hw, prefill_chunk_ops(m, ctx + done, c, kvfmt=kvfmt(m)))
        t += dt
        e += de
        done += c
    p_static = hw.static_w() + hw.cpu_cores * UNIT28["cpu_active_mw"] * 1e-3 * 0.5
    return t, e + p_static * t


def usd_per_s(hw, util):
    return hw.capex / (LIFETIME_S * util)


def evaluate(hw, m, alpha=0.75, util=0.5, ctx=8192, ks=(0, 1, 2, 3, 4, 5, 7), Bs=(1, 2, 4, 8, 16, 24, 32, 48)):
    pts = []
    for B in Bs:
        if mem_needed_gb(m, ctx, B) > hw.dram_gb:
            continue
        for k in ks:
            r = decode_point(hw, m, ctx, B, k, alpha)
            if r is None:
                continue
            t, e, toks = r
            cost = (usd_per_s(hw, util) * t + e / 3.6e6 * ELEC_USD_PER_KWH) / toks * 1e6
            pts.append(dict(B=B, k=k, tps_stream=toks / B / t, tps_total=toks / t, usd_mtok=cost,
                            j_tok=e / toks, power_w=e / t))
    return pts


def task_cost(hw, m, alpha=0.75, util=0.5, k=3):
    """$ and seconds for the agentic episode at batch 1."""
    ctx = TASK["sys_ctx"]
    T = E = 0.0
    for _ in range(TASK["turns"]):
        pt, pe = prefill_time(hw, m, ctx, TASK["in_tok"])
        ctx += TASK["in_tok"]
        r = decode_point(hw, m, ctx + TASK["out_tok"] // 2, 1, k if (m.mtp_layers or m.draft_params) else 0, alpha)
        st, se, toks = r
        steps = TASK["out_tok"] / toks
        T += pt + steps * st
        E += pe + steps * se
        ctx += TASK["out_tok"]
    usd = usd_per_s(hw, util) * T + E / 3.6e6 * ELEC_USD_PER_KWH
    return dict(task_s=T, task_j=E, task_usd=usd)


def pareto(points, xkey, ykey, xmax=True, ymin=True):
    """Non-dominated points: maximise x, minimise y."""
    out = []
    for p in sorted(points, key=lambda p: (-p[xkey] if xmax else p[xkey])):
        if not out or (p[ykey] < out[-1][ykey] if ymin else p[ykey] > out[-1][ykey]):
            out.append(p)
    return out


def mres_for(spm_mb, mt, abuf_bytes=16384):
    """resident A-row blocks the scratchpad holds: the GEMM engine's A buffer is mres x mt rows of abuf_bytes
    (npu/rtl Params abufBytes; the headline's 1 MB = 64 rows of 16 KB at mt 32, mres 2), at least 2"""
    r = int(spm_mb * 2**20 / (mt * abuf_bytes))
    return max(2, 1 << (r.bit_length() - 1)) if r > 0 else 2


def sweep(model_key, quick=False, alpha=0.75):
    m = MODELS[model_key]
    designs = []
    nodes = ["N28", "N12", "N6", "N4"]
    mxus = [(8, 16, 32), (16, 16, 32), (16, 32, 32), (16, 32, 64), (32, 32, 64), (32, 64, 64), (64, 64, 64)]
    buses = [64, 128, 256, 384, 512]
    speeds = [8533, 9600]
    for node, (mt, nt, kt), bus, mtps, vx, spm in itertools.product(
            nodes, mxus, buses, speeds, [64, 128, 256, 512, 768, 1024], [1.0, 2.0, 4.0]):
        if quick and (vx != 256 or spm != 2.0):
            continue
        f = NODES[node]["fmax"]
        for per32 in (1.5, 2, 3, 4):
            gb = bus / 32 * per32
            hw = HWConfig(name="", node=node, f_ghz=f, mt=mt, nt=nt, kt=kt, vxu_lanes=vx, spm_mb=spm,
                          bus_bits=bus, dram_mtps=mtps, dram_gb=gb, mres=mres_for(spm, mt))
            if mem_needed_gb(m, 8192, 1) > gb:
                continue
            designs.append(hw)
            break  # smallest feasible capacity for this bus
    rows = []
    for hw in designs:
        pts = evaluate(hw, m, alpha=alpha)
        for p in pts:
            rows.append(dict(**p, peak_w=hw.peak_power_w(), node=hw.node, f=hw.f_ghz, mxu=f"{hw.mt}x{hw.nt}x{hw.kt}", tops=hw.tops,
                             vxu=hw.vxu_lanes, spm=hw.spm_mb, bus=hw.bus_bits, mtps=hw.dram_mtps, gb=hw.dram_gb,
                             die_mm2=hw.die_mm2, capex=hw.capex, die_usd=hw.die_cost()))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5-9b")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--alpha", type=float, default=0.75, help="draft-token acceptance rate")
    a = ap.parse_args()
    rows = sweep(a.model, a.quick, a.alpha)
    front = pareto(rows, "tps_stream", "usd_mtok")
    print(f"{len(rows)} points; Pareto ($/Mtok vs tok/s/stream):")
    for p in front:
        print(f"  {p['tps_stream']:7.1f} tok/s/stream  {p['tps_total']:7.1f} tot  ${p['usd_mtok']:.4f}/Mtok  "
              f"{p['j_tok']:.3f} J/tok  B={p['B']:2d} k={p['k']}  {p['node']} {p['mxu']} vxu{p['vxu']} spm{p['spm']} "
              f"{p['bus']}b@{p['mtps']} {p['gb']}GB die {p['die_mm2']:.0f}mm2 capex ${p['capex']:.0f}")
    if a.out:
        json.dump(rows, open(a.out, "w"))
