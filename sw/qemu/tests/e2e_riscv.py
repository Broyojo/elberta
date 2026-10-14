"""End-to-end LLM generation on device "npu" inside riscv64 Linux (qemu-riscv64
with the Xnpu instructions, sw/qemu), compared with the host-emulation results
of sw/torch_npu/tests/e2e_llm.py (reports/e2e_<model>.json).

    sw/qemu/rv python3 sw/qemu/tests/e2e_riscv.py [--model Qwen/Qwen3.5-0.8B] [--tokens 32]
        [--runs bf16,w4a8,fp32] [--cpu-ref]

Reuses generate()/StepRecorder/compare helpers of e2e_llm.py (unchanged) and
writes sw/qemu/reports/e2e_riscv_<model>.json; the host report is not touched.
TORCH_NPU_DIR selects the torch_npu tree that holds the riscv64 _C extension.
"""
import argparse
import json
import os
import platform
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TN = os.path.join(ROOT, "sw", "torch_npu")
# riscv64 build of the package (sw/qemu/build_torch_npu.sh builds it in a copy)
TN_PKG = os.environ.get("TORCH_NPU_DIR", TN)
sys.path.insert(0, TN_PKG)
sys.path.insert(0, os.path.join(TN_PKG, "tests"))

t_import = time.time()
import torch  # noqa: E402

import torch_npu  # noqa: E402
from e2e_llm import agree, generate  # noqa: E402

t_import = time.time() - t_import


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--runs", default="bf16,w4a8,fp32")
    ap.add_argument("--cpu-ref", action="store_true", help="also generate on the (emulated) riscv64 CPU, bf16")
    ap.add_argument("--prompt", default="The RISC-V instruction set architecture was designed at UC Berkeley because")
    ap.add_argument("--ref", default=None, help="host-emulation json (default sw/torch_npu/reports/e2e_<model>.json)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = a.model.split("/")[-1]
    ref = json.load(open(a.ref or os.path.join(TN, "reports", f"e2e_{name}.json")))
    out = a.out or os.path.join(ROOT, "sw", "qemu", "reports", f"e2e_riscv_{name}.json")

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers

    res = dict(model=a.model, tokens=a.tokens, prompt=a.prompt, machine=platform.machine(),
               python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
               import_s=t_import, runs={})
    print(f"machine={platform.machine()} torch={torch.__version__} transformers={transformers.__version__} "
          f"import torch+torch_npu {t_import:.1f}s", flush=True)
    tok = AutoTokenizer.from_pretrained(a.model)

    def load(dt):
        t = time.time()
        m = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, attn_implementation="sdpa").eval()
        return m, time.time() - t

    # reference token lists of the host run per configuration
    refs = {"bf16": [("host npu bf16", "npu_tokens"), ("host CPU bf16", "cpu_tokens")],
            "w4a8": [("host npu W4A8", "w4a8_tokens"), ("host CPU W4A8 reference", "w4a8_cpu_tokens")],
            "fp32": [("host npu fp32", "fp32_npu_tokens"), ("host CPU fp32", "fp32_cpu_tokens")],
            "cpu_bf16": [("host CPU bf16", "cpu_tokens"), ("host npu bf16", "npu_tokens")]}

    def run(label, dt, device, quant=False):
        m, load_s = load(dt)
        t = time.time()
        if device == "npu":
            m = m.to("npu")
        if quant:
            torch_npu.quantize_model_(m)
        prep_s = time.time() - t
        p0 = torch_npu.perf_counters() if device == "npu" else None
        toks, wall, steps = generate(m, tok, a.prompt, a.tokens, device, record=(device == "npu"))
        p1 = torch_npu.perf_counters() if device == "npu" else None
        r = dict(tokens=toks, text=tok.decode(toks), load_s=load_s, prep_s=prep_s, wall_s=wall)
        if steps:
            r["steps"] = [{k: s[k] for k in ("step", "q_len", "wall_s", "calls", "descs", "bytes_rd", "bytes_wr",
                                             "macs", "fmacs", "vec_elems", "fallback_calls")} for s in steps]
            r["last_step_native_ops"] = steps[-1]["native_ops"]
            r["last_step_fallback_ops"] = steps[-1]["fallback_ops"]
            r["perf_counters_delta"] = {k: p1[k] - p0[k] for k in p1}
        for rl, key in refs[label]:
            if ref.get(key):
                s, n, f = agree(ref[key], toks)
                r.setdefault("vs", {})[rl] = dict(equal=s, n=n, first_divergence=f)
        res["runs"][label] = r
        print(f"== {label} ({device}): {r['text']!r}\n   load {load_s:.1f}s, generate {wall:.1f}s; "
              + "; ".join(f"{k}: {v['equal']}/{v['n']} equal" for k, v in r.get("vs", {}).items()), flush=True)
        json.dump(res, open(out, "w"), indent=1)
        del m

    for label in [x for x in a.runs.split(",") if x]:
        if label == "bf16":
            run("bf16", torch.bfloat16, "npu")
        elif label == "w4a8":
            run("w4a8", torch.bfloat16, "npu", quant=True)
        elif label == "fp32":
            run("fp32", torch.float32, "npu")
    if a.cpu_ref:
        run("cpu_bf16", torch.bfloat16, "cpu")
    print("wrote", out)


if __name__ == "__main__":
    main()
