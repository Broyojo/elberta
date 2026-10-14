"""End-to-end: greedy generation with a Hugging Face LLM on device "npu".

    python e2e_llm.py [--model Qwen/Qwen3.5-0.8B] [--tokens 32] [--dtype bfloat16]

1. reference: greedy generation on the CPU
2. same model on "npu" (native NPU kernels + zero-copy CPU fallback): tokens compared
3. W4A8: torch_npu.quantize_model_ (all nn.Linear except lm_head -> Q4Linear)
   on "npu", compared with the bf16 CPU tokens and with the same quantised model
   run with the CPU reference implementation of npu::linear_w4a8
Per forward call (prefill + each decode step) the NPU work reported by
torch_npu.stats() is recorded; results go to reports/e2e_<model>.md (+ .json).
"""
import argparse
import json
import os
import time

import torch

import torch_npu

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "..", "reports")


class StepRecorder:
    """Forward hooks on the top-level model: one record per forward (= generation step)."""

    def __init__(self, model):
        self.steps = []
        self._t = 0.0
        self.h1 = model.register_forward_pre_hook(self.pre, with_kwargs=True)
        self.h2 = model.register_forward_hook(self.post, with_kwargs=True)

    def pre(self, mod, args, kwargs):
        torch_npu.reset_stats()
        ids = kwargs.get("input_ids", args[0] if args else None)
        self._len = int(ids.shape[-1]) if ids is not None else -1
        self._t = time.time()

    def post(self, mod, args, kwargs, out):
        dt = time.time() - self._t
        st, fb = torch_npu.stats(), torch_npu.fallback_stats()
        tot = st.pop("_total")
        self.steps.append(dict(step=len(self.steps), q_len=self._len, wall_s=dt, **tot,
                               native_ops={k: v for k, v in st.items() if v["descs"]},
                               fallback_ops=fb, fallback_calls=sum(fb.values())))

    def remove(self):
        self.h1.remove()
        self.h2.remove()


def generate(model, tok, prompt, n, device, record=False):
    ids = tok(prompt, return_tensors="pt").to(device)
    rec = StepRecorder(model) if record else None
    t = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, num_beams=1)
    wall = time.time() - t
    if rec:
        rec.remove()
    new = out[0, ids["input_ids"].shape[-1]:].cpu().tolist()
    return new, wall, (rec.steps if rec else None)


def agree(a, b):
    n = min(len(a), len(b))
    same = sum(int(x == y) for x, y in zip(a, b))
    first = next((i for i in range(n) if a[i] != b[i]), None)
    return same, n, first


def fmt_int(x):
    return f"{x:,}"


def logits_tf(model, ids, device):
    """teacher-forced logits [T, V] (fp32, on the CPU) for a full token sequence"""
    with torch.no_grad():
        return model(input_ids=ids.to(device)).logits[0].float().cpu()


def compare_logits(ref, got, plen):
    """over the positions that predict generated tokens"""
    r, g = ref[plen - 1:-1], got[plen - 1:-1]
    top_r, top_g = r.argmax(-1), g.argmax(-1)
    cos = torch.nn.functional.cosine_similarity(r, g, dim=-1)
    srt = r.sort(-1, descending=True).values
    margin = (srt[:, 0] - srt[:, 1])
    dis = (top_r != top_g).nonzero().flatten().tolist()
    return dict(top1_agree=int((top_r == top_g).sum()), positions=int(r.shape[0]),
                max_abs_diff=float((r - g).abs().max()), mean_abs_diff=float((r - g).abs().mean()),
                ref_logit_absmax=float(r.abs().max()), min_cos=float(cos.min()), mean_cos=float(cos.mean()),
                disagree_pos=dis, ref_margin_at_disagree=[float(margin[i]) for i in dis],
                ref_margin_median=float(margin.median()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prompt", default="The RISC-V instruction set architecture was designed at UC Berkeley because")
    ap.add_argument("--no-w4a8-cpu", action="store_true", help="skip the (slow) CPU reference run of the W4A8 model")
    ap.add_argument("--no-fp32", action="store_true", help="skip the fp32 CPU-vs-npu generation")
    ap.add_argument("--report-only", action="store_true", help="rewrite the .md from the saved .json")
    a = ap.parse_args()
    if a.report_only:
        write_report(json.load(open(os.path.join(REPORTS, f"e2e_{a.model.split('/')[-1]}.json"))))
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    load = lambda dt: AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, attn_implementation="sdpa").eval()
    res = dict(model=a.model, dtype=a.dtype, prompt=a.prompt, tokens=a.tokens, torch=torch.__version__)
    pids = tok(a.prompt, return_tensors="pt")["input_ids"]
    plen = pids.shape[-1]

    print("== CPU reference")
    m = load(dtype)
    res["params_M"] = sum(p.numel() for p in m.parameters()) / 1e6
    cpu_tok, cpu_wall, _ = generate(m, tok, a.prompt, a.tokens, "cpu")
    print(tok.decode(cpu_tok), f"({cpu_wall:.1f}s)")
    full = torch.cat([pids, torch.tensor([cpu_tok])], -1)
    L_cpu = logits_tf(m, full, "cpu")

    print("== npu", a.dtype)
    m = m.to("npu")
    npu_tok, npu_wall, npu_steps = generate(m, tok, a.prompt, a.tokens, "npu", record=True)
    print(tok.decode(npu_tok), f"({npu_wall:.1f}s)")
    res["npu_logits_vs_cpu"] = compare_logits(L_cpu, logits_tf(m, full, "npu"), plen)
    print(res["npu_logits_vs_cpu"])

    print("== npu W4A8")
    torch_npu.quantize_model_(m)
    q_tok, q_wall, q_steps = generate(m, tok, a.prompt, a.tokens, "npu", record=True)
    print(tok.decode(q_tok), f"({q_wall:.1f}s)")
    L_q = logits_tf(m, full, "npu")
    res["w4a8_logits_vs_cpu_bf16"] = compare_logits(L_cpu, L_q, plen)
    print(res["w4a8_logits_vs_cpu_bf16"])
    qcpu_tok = None
    if not a.no_w4a8_cpu:
        print("== CPU W4A8 reference (npu::linear_w4a8 CPU implementation)")
        m = m.to("cpu")
        qcpu_tok, qcpu_wall, _ = generate(m, tok, a.prompt, a.tokens, "cpu")
        print(tok.decode(qcpu_tok), f"({qcpu_wall:.1f}s)")
        res["w4a8_logits_npu_vs_cpuref"] = compare_logits(logits_tf(m, full, "cpu"), L_q, plen)
    del m

    if not a.no_fp32:
        print("== fp32: CPU vs npu")
        m = load(torch.float32)
        f_cpu, f_cpu_wall, _ = generate(m, tok, a.prompt, a.tokens, "cpu")
        fullf = torch.cat([pids, torch.tensor([f_cpu])], -1)
        Lf_cpu = logits_tf(m, fullf, "cpu")
        m = m.to("npu")
        f_npu, f_npu_wall, f_steps = generate(m, tok, a.prompt, a.tokens, "npu", record=True)
        print(tok.decode(f_cpu), "|", tok.decode(f_npu))
        res.update(fp32_cpu_tokens=f_cpu, fp32_npu_tokens=f_npu, fp32_text=tok.decode(f_cpu),
                   fp32_npu_text=tok.decode(f_npu), fp32_cpu_wall_s=f_cpu_wall, fp32_npu_wall_s=f_npu_wall,
                   fp32_logits=compare_logits(Lf_cpu, logits_tf(m, fullf, "npu"), plen))
        print(res["fp32_logits"])

    res.update(cpu_tokens=cpu_tok, npu_tokens=npu_tok, w4a8_tokens=q_tok, w4a8_cpu_tokens=qcpu_tok,
               cpu_text=tok.decode(cpu_tok), npu_text=tok.decode(npu_tok), w4a8_text=tok.decode(q_tok),
               cpu_wall_s=cpu_wall, npu_wall_s=npu_wall, w4a8_wall_s=q_wall, npu_steps=npu_steps, w4a8_steps=q_steps)
    write_report(res)


def write_report(r):
    name = r["model"].split("/")[-1]
    os.makedirs(REPORTS, exist_ok=True)
    json.dump(r, open(os.path.join(REPORTS, f"e2e_{name}.json"), "w"), indent=1)
    s1, n1, f1 = agree(r["cpu_tokens"], r["npu_tokens"])
    s2, n2, f2 = agree(r["cpu_tokens"], r["w4a8_tokens"])
    L = [f"# End-to-end: {r['model']} on device `npu`", "",
         f"Greedy generation of {r['tokens']} tokens, {r['dtype']} weights/activations, "
         f"HF transformers `attn_implementation=\"sdpa\"`, torch {r['torch']}, host emulation (functional model). "
         f"Model: {r['params_M']:.0f} M parameters.", "",
         f"Prompt: `{r['prompt']}`", "",
         "| run | tokens equal to CPU bf16 | first divergence | wall time |", "|---|---|---|---|",
         f"| CPU (reference) | - | - | {r['cpu_wall_s']:.1f} s |",
         f"| npu {r['dtype']} | {s1}/{n1} | {'none' if f1 is None else f1} | {r['npu_wall_s']:.1f} s |",
         f"| npu W4A8 (quantize_model_) | {s2}/{n2} | {'none' if f2 is None else f2} | {r['w4a8_wall_s']:.1f} s |"]
    if r.get("w4a8_cpu_tokens"):
        s3, n3, f3 = agree(r["w4a8_cpu_tokens"], r["w4a8_tokens"])
        L.append(f"| W4A8: npu vs CPU reference of the same quantised model | {s3}/{n3} | "
                 f"{'none' if f3 is None else f3} | - |")
    if r.get("fp32_npu_tokens") is not None:
        s4, n4, f4 = agree(r["fp32_cpu_tokens"], r["fp32_npu_tokens"])
        L.append(f"| fp32: npu vs CPU fp32 | {s4}/{n4} | {'none' if f4 is None else f4} | "
                 f"{r['fp32_npu_wall_s']:.1f} s (CPU {r['fp32_cpu_wall_s']:.1f} s) |")

    def lrow(name, c):
        dis = ", ".join(f"{p} (ref top-2 margin {m:.3f})" for p, m in zip(c["disagree_pos"], c["ref_margin_at_disagree"]))
        return (f"| {name} | {c['top1_agree']}/{c['positions']} | {c['max_abs_diff']:.3g} (max /logit/ "
                f"{c['ref_logit_absmax']:.1f}) | {c['mean_abs_diff']:.3g} | {c['min_cos']:.6f} | "
                f"{c['ref_margin_median']:.3f} | {dis or '-'} |")
    L += ["", "Teacher-forced logits on the CPU-generated sequence (prompt + generated tokens; one forward pass, "
          "positions that predict generated tokens):", "",
          "| comparison | top-1 agree | max abs diff | mean abs diff | min cosine | median ref top-2 margin | "
          "disagreeing positions |", "|---|---|---|---|---|---|---|",
          lrow(f"npu {r['dtype']} vs CPU {r['dtype']}", r["npu_logits_vs_cpu"]),
          lrow("npu W4A8 vs CPU " + r["dtype"], r["w4a8_logits_vs_cpu_bf16"])]
    if r.get("w4a8_logits_npu_vs_cpuref"):
        L.append(lrow("npu W4A8 vs CPU reference W4A8", r["w4a8_logits_npu_vs_cpuref"]))
    if r.get("fp32_logits"):
        L.append(lrow("npu fp32 vs CPU fp32", r["fp32_logits"]))
    L += ["", "Notes: bf16 logits on the NPU and on the CPU differ by bf16 rounding of different accumulation orders "
          "(sequential fp32 FMA GEMM, microcoded transcendentals, single rounding per op); greedy decoding flips only "
          "where the CPU's top-2 logit margin is about one bf16 ulp (column 'disagreeing positions'), after which the "
          "continuations differ.  In fp32 the NPU reproduces the CPU tokens exactly.  The W4A8 model "
          "(all Linear layers except the tied lm_head at 4 bit) is compared with the bf16 model (quantisation error) "
          "and with the CPU reference implementation of the same W4A8 arithmetic (backend correctness)."]
    L += ["", "Generated text:", "",
          f"* CPU: `{r['cpu_text']!r}`", f"* npu {r['dtype']}: `{r['npu_text']!r}`", f"* npu W4A8: `{r['w4a8_text']!r}`"]
    if r.get("fp32_text"):
        L += [f"* CPU fp32: `{r['fp32_text']!r}`", f"* npu fp32: `{r['fp32_npu_text']!r}`"]
    L += ["",
          "Wall time is the host-emulation time of the functional model, not a performance estimate.", ""]
    for key, title in (("npu_steps", f"npu {r['dtype']}"), ("w4a8_steps", "npu W4A8")):
        steps = r[key]
        L += [f"## Per-step NPU work: {title}", "",
              "From `torch_npu.stats()` (NPU performance counters around every native kernel). "
              "descs = descriptors executed; bytes = DMA bytes read/written; fmacs = FP MACs (FP GEMM); "
              "macs = INT MACs (W4A8 GEMM); vec = VXU lane-ops; fallback = ops run by the zero-copy CPU fallback.", "",
              "| step | q_len | descs | bytes_rd | bytes_wr | fmacs | macs | vec lane-ops | native kernel calls | fallback calls |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in steps:
            ncalls = sum(v["calls"] for v in s["native_ops"].values())
            L.append(f"| {s['step']} | {s['q_len']} | {fmt_int(s['descs'])} | {fmt_int(s['bytes_rd'])} | "
                     f"{fmt_int(s['bytes_wr'])} | {fmt_int(s['fmacs'])} | {fmt_int(s['macs'])} | "
                     f"{fmt_int(s['vec_elems'])} | {ncalls} | {s['fallback_calls']} |")
        if len(steps) > 1:
            d = steps[-1]
            L += ["", f"Breakdown of the last decode step (step {d['step']}) by native op:", "",
                  "| op | calls | descs | bytes_rd | bytes_wr | fmacs | macs | vec lane-ops |", "|---|---|---|---|---|---|---|---|"]
            for k, v in sorted(d["native_ops"].items(), key=lambda kv: -kv[1]["bytes_rd"]):
                L.append(f"| `{k}` | {v['calls']} | {fmt_int(v['descs'])} | {fmt_int(v['bytes_rd'])} | "
                         f"{fmt_int(v['bytes_wr'])} | {fmt_int(v['fmacs'])} | {fmt_int(v['macs'])} | {fmt_int(v['vec_elems'])} |")
            L += ["", "CPU-fallback ops in that step: " +
                  (", ".join(f"`{k}` x{v}" for k, v in sorted(d["fallback_ops"].items(), key=lambda kv: -kv[1])) or "none"), ""]
    path = os.path.join(REPORTS, f"e2e_{name}.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
