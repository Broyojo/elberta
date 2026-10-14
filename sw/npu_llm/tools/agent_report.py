#!/usr/bin/env python
"""reports/agent_demo.md from runs/agent_demo/*.json (tools/agent_demo.py) and the
trace summaries (DRAM per decode step / per MTP round)."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def trace_round(tdir, model):
    """(decode MB/step, MTP round MB) from runs/traces/<model>/"""
    def tot(files):
        return sum(json.load(open(f))["totals"]["dram_bytes"] for f in files) / 1e6
    dec = sorted(glob.glob(os.path.join(tdir, model, "decode_ctx1k", "*.json")))
    mtp = sorted(glob.glob(os.path.join(tdir, model, "mtp_k3", "*.json")),
                 key=lambda x: int(os.path.basename(x).split("_")[1]))
    return (tot(dec[:1]) if dec else None, tot(mtp[:3]) if len(mtp) >= 3 else None)


def main():
    runs = sys.argv[1]
    out = ["# Agentic demo: 2-turn tool use on the NPU path", "",
           "`tools/agent_demo.py` renders the Qwen3.5 chat template (HF tokenizer, `enable_thinking=False`) with a",
           "system prompt carrying three JSON tool schemas (`get_weather`, `search_files`, `run_python`) and a user",
           "request that needs a tool.  `npu-llm --serve` (W4A8 weights, int8 activations, int8 KV cache, LM head Q8,",
           "MTP speculative decoding k = 3) generates the tool call; a fake tool result is appended as the",
           "`<tool_response>` turn and the model writes the final answer.  The session keeps its KV caches and",
           "Gated-DeltaNet states between the turns: turn 2 prefills only the new tokens (the model's own",
           "`<|im_end|>` + the tool response + the generation prompt).  The text the session consumed is identical to",
           "the HF chat-template rendering of the whole 2-turn conversation (checked in the script output).",
           "Host emulation on the EIC server (functional model executes every descriptor; wall-clock times are",
           "emulation times, not NPU times).", ""]
    for f in sorted(glob.glob(os.path.join(runs, "agent_demo", "qwen3.5-*.json")), reverse=True):
        d = json.load(open(f))
        t1, t2 = d["turns"]
        consumed = d["prompt_text"] + t1["output"] + t2["input_text"]
        same = consumed == d.get("template_rendering_turn2")
        name = d["model"]
        dec_mb, round_mb = trace_round(os.path.join(runs, "traces"), name)
        out += [f"## {name}", ""]
        out += ["### Transcript", "", "**System + tools** (rendered by the chat template; abridged):", "",
                "```", d["system"], "tools: " + ", ".join(t["function"]["name"] for t in d["tools"]), "```", "",
                f"**User:** {d['user']}", "", "**Assistant (turn 1, generated on the NPU):**", "", "```",
                t1["output"], "```", "",
                f"Parsed tool call: `{json.dumps(t1['tool_calls'])}` — valid against the schema: "
                f"**{all(t1['tool_call_valid']) and len(t1['tool_calls']) > 0}** ({', '.join(t1['tool_call_check'])}); "
                "arguments serialise to JSON.", "",
                f"**Tool result (fake):** `{json.dumps(d['tool_result'])}`", "",
                "**Assistant (turn 2, final answer):**", "", "```", t2["output"], "```", "",
                f"Session text == HF template rendering of the conversation: **{same}**", ""]
        out += ["### Statistics", "",
                "| | turn 1 (tool call) | turn 2 (answer) | total |", "|---|---|---|---|"]

        def row(label, k, fmt="{}"):
            a, b = t1[k], t2[k]
            tot = a + b if isinstance(a, (int, float)) else ""
            return f"| {label} | {fmt.format(a)} | {fmt.format(b)} | {fmt.format(tot) if tot != '' else ''} |"
        out += [row("prefill tokens", "prompt_tokens"), row("generated tokens", "gen_tokens"),
                row("main-model steps (MTP rounds)", "steps"), row("drafted tokens", "draft_tokens"),
                row("accepted drafts", "accepted"), row("descriptors (prefill + decode)", "total_descs"),
                row("descriptors in decode", "decode_descs"), row("npu.exec calls", "total_execs")]
        tps1 = (t1["gen_tokens"] - 1) / max(1, t1["steps"])
        tps2 = (t2["gen_tokens"] - 1) / max(1, t2["steps"])
        out += [f"| tokens / step | {tps1:.2f} | {tps2:.2f} | |",
                f"| descriptors / step | {t1['decode_descs'] / max(1, t1['steps']):.0f} | {t2['decode_descs'] / max(1, t2['steps']):.0f} | |",
                f"| context length after the turn | {t1['context_len']} | {t2['context_len']} | |",
                f"| host-emulation wall time (prefill / decode, s) | {t1['prefill_s']:.0f} / {t1['decode_s']:.0f} | "
                f"{t2['prefill_s']:.0f} / {t2['decode_s']:.0f} | |", ""]
        if dec_mb and round_mb:
            steps = t1["steps"] + t2["steps"]
            gen = t1["gen_tokens"] + t2["gen_tokens"] - 2
            out += [f"DRAM traffic estimate from the traces (`reports/traces/{name}`): a decode step at ~1k context",
                    f"moves {dec_mb / 1e3:.2f} GB, one MTP k=3 round (verify + DeltaNet fix-up + MTP drafts, full",
                    f"vocabulary draft head) {round_mb / 1e3:.2f} GB.  The {gen} decoded tokens of this episode took {steps}",
                    f"rounds: ≈ {steps * round_mb / 1e3:.0f} GB with speculation vs ≈ {gen * dec_mb / 1e3:.0f} GB for plain",
                    f"decoding ({gen * dec_mb / max(1e-9, steps * round_mb):.2f}× less DRAM traffic; the 32k draft",
                    "vocabulary option reduces the MTP part further).", ""]
    open(os.path.join(ROOT, "reports", "agent_demo.md"), "w").write("\n".join(out) + "\n")
    print("wrote reports/agent_demo.md")


if __name__ == "__main__":
    main()
