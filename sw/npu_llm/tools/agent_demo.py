#!/usr/bin/env python
"""Two-turn tool-use (function calling) episode on the NPU path.

The Qwen3.5 chat template (HF tokenizer) renders a system prompt with tool schemas
and the user request; npu-llm --serve (W4A8, KV8, MTP speculation) generates the
tool call; a fake tool result is appended as a <tool_response> user turn and the
model writes the final answer.  The session keeps its KV caches / DeltaNet state
between the turns (only the new tokens are prefilled).
Writes runs/agent_demo/<name>.json.
"""
import argparse
import json
import os
import re
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {
            "city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "search_files", "description": "Search files in a directory by glob pattern.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "run_python", "description": "Execute a short Python snippet and return stdout.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
]
SYSTEM = "You are a helpful assistant running on an edge device. Use the tools when they are needed."
USER = "What's the weather like in Atlanta right now, in Fahrenheit? Should I bring an umbrella?"
FAKE_RESULT = {"city": "Atlanta", "temperature": 71, "unit": "fahrenheit", "condition": "light rain",
               "precipitation_probability": 0.8, "wind_mph": 9}


def parse_tool_calls(text):
    """Qwen3.5 format: <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>...</function>\n</tool_call>"""
    calls = []
    for m in re.finditer(r"<tool_call>\s*<function=([\w\-\.]+)>(.*?)</function>\s*</tool_call>", text, re.S):
        args = {}
        for p in re.finditer(r"<parameter=([\w\-\.]+)>\n?(.*?)\n?</parameter>", m.group(2), re.S):
            v = p.group(2).strip()
            try:
                v = json.loads(v)
            except Exception:
                pass
            args[p.group(1)] = v
        calls.append({"name": m.group(1), "arguments": args})
    return calls


def validate_call(call):
    schema = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
    if call["name"] not in schema:
        return False, "unknown function"
    s = schema[call["name"]]
    for r in s.get("required", []):
        if r not in call["arguments"]:
            return False, f"missing required argument {r}"
    for k, v in call["arguments"].items():
        if k not in s["properties"]:
            return False, f"unknown argument {k}"
        en = s["properties"][k].get("enum")
        if en and v not in en:
            return False, f"{k}={v} not in {en}"
    json.dumps(call)  # JSON-serialisable
    return True, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="qwen3.5-9b-q4")
    ap.add_argument("--model", default="runs/models/qwen3.5-9b-q4.npullm")
    ap.add_argument("--repo", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--spec", default="mtp")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--bin", default="./build/npu-llm")
    a = ap.parse_args()
    os.chdir(ROOT)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.repo)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    prompt = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    ids = tok(prompt, add_special_tokens=False).input_ids
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads))
    cmd = [a.bin, a.model, "--serve", "-q", "--ctx", "4096", "--kv", "int8"]
    if a.spec != "none":
        cmd += ["--spec", a.spec, "--k", str(a.k)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

    def ask(append, n):
        p.stdin.write(json.dumps({"append": append, "n": n}) + "\n")
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise SystemExit("npu-llm exited")
            if line.startswith("{"):
                return json.loads(line)

    res = {"model": a.name, "spec": a.spec, "k": a.k, "system": SYSTEM, "user": USER, "tools": TOOLS,
           "prompt_text": prompt, "turns": []}
    t0 = time.time()
    r1 = ask(ids, a.n)
    text1 = tok.decode(r1["gen"])
    calls = parse_tool_calls(text1)
    checks = [validate_call(c) for c in calls]
    res["turns"].append({"input_tokens": len(ids), "output": text1, **{k: v for k, v in r1.items() if k != "gen"},
                         "tool_calls": calls, "tool_call_valid": [c[0] for c in checks],
                         "tool_call_check": [c[1] for c in checks]})
    print("turn 1:", text1, flush=True)
    # tool result as a <tool_response> user turn (Qwen3.5 template), then the assistant generation prompt;
    # the session already consumed the model's own tool-call tokens (its final <|im_end|> is consumed first)
    result = json.dumps(FAKE_RESULT)
    delta = ("\n<|im_start|>user\n<tool_response>\n" + result + "\n</tool_response><|im_end|>\n"
             "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids2 = tok(delta, add_special_tokens=False).input_ids
    r2 = ask(ids2, a.n)
    text2 = tok.decode(r2["gen"])
    res["tool_result"] = FAKE_RESULT
    res["turns"].append({"input_tokens": len(ids2) + 1, "input_text": delta, "output": text2,
                         **{k: v for k, v in r2.items() if k != "gen"}})
    print("turn 2:", text2, flush=True)
    res["wall_s"] = time.time() - t0
    p.stdin.close()
    p.wait()
    # reference rendering of the whole episode by the HF template (for the transcript)
    msgs2 = msgs + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": c} for c in calls]},
                    {"role": "tool", "content": result}]
    try:
        res["template_rendering_turn2"] = tok.apply_chat_template(msgs2, tools=TOOLS, tokenize=False,
                                                                  add_generation_prompt=True, enable_thinking=False)
    except Exception as ex:
        res["template_rendering_turn2"] = f"(template error: {ex})"
    os.makedirs("runs/agent_demo", exist_ok=True)
    json.dump(res, open(f"runs/agent_demo/{a.name}.json", "w"), indent=1)
    print("wrote", f"runs/agent_demo/{a.name}.json")


if __name__ == "__main__":
    main()
