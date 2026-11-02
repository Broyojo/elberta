#!/usr/bin/env python3
"""Check the performance model against the FPGA prototype, op category by op category: the product NPU tile
(NpuFpgaPerfConfig: 4 x 8 MXU, 16 lanes, one 64-byte memory port) at 50 MHz decoding Qwen3.5-2B / 4B / 9B (q4,
greedy, ~40-token context) on Linux, with the per-descriptor NPU profile of each decode step
(docs/results/fpga/v3_models/profile_*.json: npu-llm NL_HWPROF, fpga/host/prof_analyze.py; socperf_v3, 2 MB pages).

The model is set up as the board: the weight stream the build reaches (measured: B/cycle of its weight GEMMs), the
board's memory latency, and the pre-ring GEMM epilogue of that RTL (rows one after another).
   python3 model/fpga_calib.py [v3|v4|v5]   -> docs/results/fpga/model_vs_fpga[_v4|_v5].json
   python3 model/fpga_calib.py v10 | v12    -> docs/results/fpga/model_vs_fpga_v10.json: socperf_v10 with the
       production numerics (fpga/host/runs/numerics.sh, numerics9.sh profiled runs: fp32 state, fp16 state [+ scores])"""
import json, os, sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../fpga/host"))
from hw import HWConfig
from workloads import MODELS, decode_step_ops

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
F = 0.05  # GHz
BUILD = sys.argv[1] if len(sys.argv) > 1 else "v3"
PROF = os.path.join(ROOT, f"docs/results/fpga/{BUILD}_models/profile_{{}}.json")
# FPGA tile: 4 x 8 MXU (x 32), 16 vector lanes, 2 MB L2, one 64-byte memory port = 3.2 GB/s at 50 MHz
BOARD = HWConfig(name="fpga-perf-tile", node="N28", f_ghz=F, mt=4, nt=8, kt=32, vxu_lanes=16, vxu_vl_max=16, sfu_lanes=4,
                 spm_mb=0.5, l2_mb=2.0, cpu_cores=1, bus_bits=512, dram_mtps=50, dram_gb=12,
                 dram_lat_cycles=44, l2_lat_cycles=20, epi_row_serial=True, ports=1)

# profile labels (npu-llm graph labels) -> categories; the model's ops -> the same categories
CATS = {
    "LM head": ["lm_head", "argmax"],
    "weight GEMMs": ["mlp.gate_up", "mlp.down", "dn.in_proj", "dn.out_proj", "attn.qkv", "attn.o_proj"],
    "DeltaNet": ["dn.recur", "dn.chunk", "dn.chunk_inv", "dn.conv", "dn.gates", "dn.qk_l2norm", "dn.out_norm", "dn.conv_shift",
                 "dn.regs"],
    "attention": ["attn.qk", "attn.pv", "attn.softmax", "attn.q_quant", "attn.kv_write", "attn.rope", "attn.qk_norm",
                  "attn.gate", "attn.regs"],
}


def model_cat(op):
    if op.kind == "gemm":
        return "LM head" if op.name == "lm_head" else "weight GEMMs"
    return {"state": "DeltaNet", "attn": "attention"}.get(op.kind, "other VXU")


def runs():
    """(model, label, profile, state bytes, fp16 scores, context, rows per sequence T)"""
    if BUILD not in ("v10", "v12", "v12mtp", "v13", "v13mtp"):
        for key, tag in (("qwen3.5-2b", "2b"), ("qwen3.5-4b", "4b"), ("qwen3.5-9b", "9b")):
            yield key, key, json.load(open(PROF.format(tag))), 4, False, 25 + 16 // 2, 1  # the board runs kept fp32 state
        return
    from prof_analyze import analyze, load_rows
    if BUILD.endswith("mtp"):  # fpga/host/runs/mtpprof.sh: the MTP k = 3 verify step (T = 4), fp16 state + scores
        v = BUILD[:-3]
        d = os.path.join(ROOT, f"docs/results/fpga/{v}")
        for key, log in (("qwen3.5-0.8b", f"{v}_mtpprof.log"), ("qwen3.5-9b", f"{v}_mtpprof9.log")):
            if os.path.exists(os.path.join(d, log)):
                yield key, f"{key} verify T=4", analyze(load_rows(os.path.join(d, log), 0), "_T4_"), 2, True, 25 + 8, 4
        return
    d = os.path.join(ROOT, f"docs/results/fpga/{BUILD}")
    for key, log, prompt, blocks in (("qwen3.5-0.8b", f"{BUILD}_numerics.log", 25, ((0, 4, False), (1, 2, False), (2, 2, True))),
                                     ("qwen3.5-9b", f"{BUILD}_numerics9.log", 24, ((0, 4, False), (1, 2, True)))):
        if not os.path.exists(os.path.join(d, log)):
            continue
        for b, sb, s16 in blocks:
            tag = f"{key} state fp{8 * sb}" + (" + fp16 scores" if s16 else "")
            yield key, tag, analyze(load_rows(os.path.join(d, log), b)), sb, s16, prompt + 16 // 2, 1


def main():
    out = []
    for key, tag, prof, sb, s16, ctx, T in runs():
        lab = prof["by_label"]
        meas = {c: 0.0 for c in list(CATS) + ["other VXU"]}
        for name, v in lab.items():
            c = next((k for k, ls in CATS.items() if name in ls), "other VXU")
            meas[c] += v["busy"]
        wl = [l for l in CATS["weight GEMMs"] if l in lab]
        stream = sum(lab[l]["bytes_rd"] for l in wl) / sum(lab[l]["busy"] for l in wl)
        hw = replace(BOARD, gemm_gskip=False, dn_small_sweep=False, dram_eff=stream / 64, epi_row_serial=BUILD in ("v3", "v4"),  # v5: old-C ring epilogue
                     scores_f16=s16, epi_overlap=BUILD.startswith(("v12", "v13")),
                     epi_xbatch=BUILD.startswith("v13"), epi_apf=BUILD.startswith("v13"))
        # (boards up to socperf_v11: the serial-C epilogue; socperf_v12: the step-rate packer + next-block old C)
        ops = decode_step_ops(replace(MODELS[key], la_state_bytes=sb), ctx, T=T)
        mod = {c: 0.0 for c in meas}
        for o in ops:
            mod[model_cat(o)] += hw.op_time(o) * F * 1e9
        row = {"model": key, "run": tag, "weight_stream_B_per_cycle": stream,
               "measured_mcycles": prof["per_token"]["busy"] / 1e6, "model_mcycles": sum(mod.values()) / 1e6,
               "by_category": {c: {"measured_mcycles": meas[c] / 1e6, "model_mcycles": mod[c] / 1e6} for c in meas}}
        out.append(row)
        print(f"{tag}: measured {row['measured_mcycles']:.1f} M cycles/token, model {row['model_mcycles']:.1f} "
              f"({row['model_mcycles'] / row['measured_mcycles'] - 1:+.1%}); weight stream {stream:.1f} B/cycle")
        for c, v in row["by_category"].items():
            print(f"   {c:<14} measured {v['measured_mcycles']:7.2f}  model {v['model_mcycles']:7.2f}")
    json.dump(out, open(os.path.join(ROOT, f"docs/results/fpga/model_vs_fpga{'' if BUILD == 'v3' else '_' + BUILD}.json"), "w"),
              indent=1)


def batch_check(build="v13", log="batch9", tag="batch", sweep=False, engines=1):
    """fpga/host/runs/batch_prod.sh on the board: NPU cycles per step of batched greedy / MTP (k = 2) decode of
    Qwen3.5-9B with the production numerics (fp16 state and scores, INT4 KV) against the model at the same batch"""
    import re
    from workloads import mtp_draft_ops
    log = open(os.path.join(ROOT, f"docs/results/fpga/{build}/{build}_{log}.log"), errors="replace").read()
    m = replace(MODELS["qwen3.5-9b"], la_state_bytes=2)
    out = []
    for hdr, body in re.findall(r"=== \S+ (batch \d+ [^\n]*)\n(.*?)(?==== |\Z)", log, re.S):
        B = int(re.search(r"batch (\d+)", hdr).group(1))
        if "profiled" in hdr:  # per-descriptor fences: not a step time
            continue
        mtp = "mtp" in hdr
        js = re.search(r'"npu_decode": \{\s*"busy_cycles": (\d+)', body)
        st = re.search(r'"steps": (\d+)', body)
        bw = re.search(r'"bytes_rd": (\d+)', body)
        done = re.search(r"^prompt \d+ tok", body, re.M)  # finished (the image has no rm: a failed run reprints the last JSON)
        if not (js and st and done) or (mtp and not re.search(r'"accepted": [1-9]', body)):
            continue  # the v13 binary had no batched MTP: those runs fell back to greedy and are not MTP steps
        meas = int(js.group(1)) / int(st.group(1))
        hw = replace(BOARD, gemm_gskip=False, dn_small_sweep=sweep, dram_eff=44.5 / 64, epi_row_serial=False, scores_f16=True, epi_overlap=True,
                     epi_xbatch=True, epi_apf=True, state_lazy=1)
        if engines > 1 and "NL_VXU_ENGINES=1" not in hdr:  # VEC ops split over the engines (npu-llm split_engines)
            hw = replace(hw, vxu_lanes=hw.vxu_lanes * engines)
        ctx = 25 + 6
        km = re.search(r"mtp k=(\d+)", hdr)
        kd = int(km.group(1)) if km else 2  # drafts
        T = kd + 1 if mtp else 1
        ops = decode_step_ops(m, ctx, T=T, B=B, kvfmt="q4r")
        if mtp:
            dv = re.search(r"--draft-vocab (\d+)", hdr)  # npu-llm default: the full head
            dv = int(dv.group(1)) if dv else None
            ops = ops + mtp_draft_ops(m, ctx, B=B, draft_vocab=dv, kvfmt="q4r", T=T)
            for _ in range(kd - 1):
                ops = ops + mtp_draft_ops(m, ctx, B=B, draft_vocab=dv, kvfmt="q4r")
        # npu-llm --dn-lazy: an option on linux-v20 (socperf_v14), the default at batch >= 4 from linux-v21 (socperf_v15)
        lazy = "--dn-lazy" in hdr or (build not in ("v13", "v14") and B >= 4 and "--no-dn-lazy" not in hdr)
        if lazy:
            rr = re.search(r"--dn-lazy-r (\d+)", hdr)
            hw = replace(hw, state_lazy=int(rr.group(1)) if rr else 2)
        mod = sum(hw.op_time(o) for o in ops) * F * 1e9
        out.append({"run": hdr, "B": B, "measured_mcycles_per_step": meas / 1e6, "model_mcycles_per_step": mod / 1e6})
        print(f"{hdr:22} measured {meas / 1e6:7.1f} M cycles/step, model {mod / 1e6:7.1f} ({mod / meas - 1:+.1%})")
    json.dump(out, open(os.path.join(ROOT, f"docs/results/fpga/model_vs_fpga_{build}{tag}.json"), "w"), indent=1)


def batchprof_check(build="v13", log="batchprof9", tag="batchprof", sweep=False):
    """fpga/host/runs/batchprof.sh: per-descriptor profile of batched MTP (k = 2) on the board, per graph (verify step,
    DeltaNet fix-up, batched draft) and category, against the model's ops for the same step"""
    import re
    from prof_analyze import analyze, load_rows
    from workloads import mtp_draft_ops
    path = os.path.join(ROOT, f"docs/results/fpga/{build}/{build}_{log}.log")
    text = open(path, errors="replace").read()
    # tags: L npu-llm --dn-lazy (batch_v19.sh); G / N the dot products grouped or not (batch_v24.sh)
    Bs = re.findall(r"=== prof\.csv begin batch (\d+)(\w*)", text)
    Ks = [int(k) for k in re.findall(r"=== \S+ batch \d+ mtp k=(\d+) profiled", text)] or [2] * len(Bs)
    m = replace(MODELS["qwen3.5-9b"], la_state_bytes=2)
    hw = replace(BOARD, gemm_gskip=False, dn_small_sweep=sweep, dram_eff=44.5 / 64, epi_row_serial=False, scores_f16=True, epi_overlap=True, epi_xbatch=True,
                 epi_apf=True, state_lazy=1)
    out = []
    for blk, (B, tg) in enumerate(Bs):
        B = int(B)
        kd = Ks[blk] if blk < len(Ks) else 2
        lz = tg == "L" or (build not in ("v13", "v14") and B >= 4)  # --dn-lazy: the default at batch >= 4 from linux-v21
        hwb = replace(hw, state_lazy=2) if lz else hw
        rows = load_rows(path, blk)
        T, ctx = kd + 1, 25 + 4
        meas = {}
        for g, sub in (("verify", f"step_B{B}_T{T}_"), ("fix-up", "gdn_f"), ("draft", "mtpb_")):  # gdn_fixup / gdn_flush
            try:
                a = analyze(rows, sub)
            except SystemExit:
                continue
            for name, v in a["by_label"].items():
                n2 = name[4:] if name.startswith("mtp.") else name  # the draft graph's labels: mtp.attn.qk, mtp.fc, ...
                c = "weight GEMMs" if n2 in ("fc", "layer") else next((k for k, ls in CATS.items() if n2 in ls), "other VXU")
                if g == "verify" and name.startswith("dn.") and c != "weight GEMMs":
                    c = "DeltaNet"
                key = f"{g}: {c}" if g != "fix-up" else "verify: DeltaNet"
                meas[key] = meas.get(key, 0.0) + v["busy"]
            meas[f"{g} descriptors"] = a["per_token"]["descs"]
        mod = {}
        for o in decode_step_ops(m, ctx, T=T, B=B, kvfmt="q4r"):
            k = f"verify: {model_cat(o)}"
            mod[k] = mod.get(k, 0.0) + hwb.op_time(o) * F * 1e9
        for j in range(kd):
            for o in mtp_draft_ops(m, ctx, B=B, draft_vocab=None, kvfmt="q4r", T=T if j == 0 else 1):
                k = "draft: LM head" if o.name == "lm_head" else f"draft: {model_cat(o)}"
                mod[k] = mod.get(k, 0.0) + hwb.op_time(o) * F * 1e9
        keys = sorted({k for k in list(meas) + list(mod) if "descriptors" not in k})
        tm, tmod = sum(meas.get(k, 0) for k in keys), sum(mod.get(k, 0) for k in keys)
        print(f"batch {B}{tg} k={kd}{' --dn-lazy' if lz else ''}: measured {tm / 1e6:.1f} M cycles/step, model {tmod / 1e6:.1f} ({tmod / tm - 1:+.1%}); "
              f"descriptors/step verify {meas.get('verify descriptors', 0):.0f}, fix-up {meas.get('fix-up descriptors', 0):.0f}, "
              f"draft {meas.get('draft descriptors', 0):.0f}")
        for k in keys:
            print(f"   {k:<26} measured {meas.get(k, 0) / 1e6:8.2f}  model {mod.get(k, 0) / 1e6:8.2f}")
        out.append({"B": B, "tag": tg, "k": kd, "dn_lazy": bool(lz), "measured_mcycles": tm / 1e6, "model_mcycles": tmod / 1e6,
                    "by_category": {k: {"measured_mcycles": meas.get(k, 0) / 1e6, "model_mcycles": mod.get(k, 0) / 1e6}
                                    for k in keys}})
    json.dump(out, open(os.path.join(ROOT, f"docs/results/fpga/model_vs_fpga_{build}{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    if BUILD.endswith("batch"):
        batch_check(BUILD[:-5])
    elif BUILD.endswith("batchprof"):  # fpga/host/runs/batchprof.sh
        batchprof_check(BUILD[:-9])
    elif BUILD.endswith("b26"):  # fpga/host/runs/batch_v26.sh (socperf_v17): k = 3 profiles, B = 16 / 32
        batchprof_check(BUILD[:-3], "batch9_v26", "b26prof", sweep=True)
    elif BUILD.endswith("b25"):  # fpga/host/runs/batch_v25.sh (socperf_v17): one VXU engine against two
        batch_check(BUILD[:-3], "batch9_v25", "b25", sweep=True, engines=2)
    elif BUILD.endswith("b24"):  # fpga/host/runs/batch_v24.sh: k = 4 profile and runs (decay recurrence, forward sweep), k = 1 dots grouped
        batchprof_check(BUILD[:-3], "batch9_v24", "b24prof", sweep=True)
        batch_check(BUILD[:-3], "batch9_v24", "b24", sweep=True)
    elif BUILD.endswith("bk4"):  # fpga/host/runs/batch_k4.sh: k = 4
        batch_check(BUILD[:-3], "batch9_k4", "bk4")
    elif BUILD.endswith("b23"):  # fpga/host/runs/batch_v23.sh: --dn-lazy-r 4 against 2
        batch_check(BUILD[:-3], "batch9_v23", "b23")
    elif BUILD.endswith("b21"):  # fpga/host/runs/batch_v21.sh: the one-pass conv against CONV2 + CONV2_SILU
        batch_check(BUILD[:-3], "batch9_v21", "b21")
    elif BUILD.endswith("b19"):  # fpga/host/runs/batch_v19.sh: profiles, then the batched MTP runs
        batchprof_check(BUILD[:-3], "batch9_v20", "b19prof")
        batch_check(BUILD[:-3], "batch9_v20", "b19")
    elif BUILD.endswith("mtpb"):  # fpga/host/runs/batch_mtp.sh
        batch_check(BUILD[:-4], "mtp9", "mtpb")
    else:
        main()
