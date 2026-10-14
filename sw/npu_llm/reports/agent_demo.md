# Agentic demo: 2-turn tool use on the NPU path

`tools/agent_demo.py` renders the Qwen3.5 chat template (HF tokenizer, `enable_thinking=False`) with a
system prompt carrying three JSON tool schemas (`get_weather`, `search_files`, `run_python`) and a user
request that needs a tool.  `npu-llm --serve` (W4A8 weights, int8 activations, int8 KV cache, LM head Q8,
MTP speculative decoding k = 3) generates the tool call; a fake tool result is appended as the
`<tool_response>` turn and the model writes the final answer.  The session keeps its KV caches and
Gated-DeltaNet states between the turns: turn 2 prefills only the new tokens (the model's own
`<|im_end|>` + the tool response + the generation prompt).  The text the session consumed is identical to
the HF chat-template rendering of the whole 2-turn conversation (checked in the script output).
Host emulation on the EIC server (functional model executes every descriptor; wall-clock times are
emulation times, not NPU times).

## qwen3.5-9b-q4

### Transcript

**System + tools** (rendered by the chat template; abridged):

```
You are a helpful assistant running on an edge device. Use the tools when they are needed.
tools: get_weather, search_files, run_python
```

**User:** What's the weather like in Atlanta right now, in Fahrenheit? Should I bring an umbrella?

**Assistant (turn 1, generated on the NPU):**

```
<tool_call>
<function=get_weather>
<parameter=city>
Atlanta
</parameter>
<parameter=unit>
fahrenheit
</parameter>
</function>
</tool_call><|im_end|>
```

Parsed tool call: `[{"name": "get_weather", "arguments": {"city": "Atlanta", "unit": "fahrenheit"}}]` — valid against the schema: **True** (ok); arguments serialise to JSON.

**Tool result (fake):** `{"city": "Atlanta", "temperature": 71, "unit": "fahrenheit", "condition": "light rain", "precipitation_probability": 0.8, "wind_mph": 9}`

**Assistant (turn 2, final answer):**

```
The weather in Atlanta is currently 71°F with light rain. Yes, you should definitely bring an umbrella, as there is an 80% chance of precipitation.<|im_end|>
```

Session text == HF template rendering of the conversation: **True**

### Statistics

| | turn 1 (tool call) | turn 2 (answer) | total |
|---|---|---|---|
| prefill tokens | 462 | 64 | 526 |
| generated tokens | 39 | 36 | 75 |
| main-model steps (MTP rounds) | 10 | 12 | 22 |
| drafted tokens | 30 | 36 | 66 |
| accepted drafts | 30 | 25 | 55 |
| descriptors (prefill + decode) | 27137 | 19008 | 46145 |
| descriptors in decode | 14562 | 17494 | 32056 |
| npu.exec calls | 46 | 38 | 84 |
| tokens / step | 3.80 | 2.92 | |
| descriptors / step | 1456 | 1458 | |
| context length after the turn | 502 | 603 | |
| host-emulation wall time (prefill / decode, s) | 93 / 44 | 12 / 56 | |

DRAM traffic estimate from the traces (`reports/traces/qwen3.5-9b-q4`): a decode step at ~1k context
moves 5.23 GB, one MTP k=3 round (verify + DeltaNet fix-up + MTP drafts, full
vocabulary draft head) 9.05 GB.  The 73 decoded tokens of this episode took 22
rounds: ≈ 199 GB with speculation vs ≈ 382 GB for plain
decoding (1.92× less DRAM traffic; the 32k draft
vocabulary option reduces the MTP part further).

## qwen3.5-4b-q4

### Transcript

**System + tools** (rendered by the chat template; abridged):

```
You are a helpful assistant running on an edge device. Use the tools when they are needed.
tools: get_weather, search_files, run_python
```

**User:** What's the weather like in Atlanta right now, in Fahrenheit? Should I bring an umbrella?

**Assistant (turn 1, generated on the NPU):**

```
<tool_call>
<function=get_weather>
<parameter=city>
Atlanta
</parameter>
<parameter=unit>
fahrenheit
</parameter>
</function>
</tool_call><|im_end|>
```

Parsed tool call: `[{"name": "get_weather", "arguments": {"city": "Atlanta", "unit": "fahrenheit"}}]` — valid against the schema: **True** (ok); arguments serialise to JSON.

**Tool result (fake):** `{"city": "Atlanta", "temperature": 71, "unit": "fahrenheit", "condition": "light rain", "precipitation_probability": 0.8, "wind_mph": 9}`

**Assistant (turn 2, final answer):**

```
It's currently 71°F in Atlanta with light rain conditions. Given the 80% chance of precipitation and light rain, yes, you should bring an umbrella!<|im_end|>
```

Session text == HF template rendering of the conversation: **True**

### Statistics

| | turn 1 (tool call) | turn 2 (answer) | total |
|---|---|---|---|
| prefill tokens | 462 | 64 | 526 |
| generated tokens | 39 | 36 | 75 |
| main-model steps (MTP rounds) | 10 | 11 | 21 |
| drafted tokens | 30 | 33 | 63 |
| accepted drafts | 30 | 27 | 57 |
| descriptors (prefill + decode) | 27137 | 17542 | 44679 |
| descriptors in decode | 14562 | 16028 | 30590 |
| npu.exec calls | 46 | 35 | 81 |
| tokens / step | 3.80 | 3.18 | |
| descriptors / step | 1456 | 1457 | |
| context length after the turn | 502 | 604 | |
| host-emulation wall time (prefill / decode, s) | 62 / 35 | 10 / 40 | |

DRAM traffic estimate from the traces (`reports/traces/qwen3.5-4b-q4`): a decode step at ~1k context
moves 2.94 GB, one MTP k=3 round (verify + DeltaNet fix-up + MTP drafts, full
vocabulary draft head) 5.32 GB.  The 73 decoded tokens of this episode took 21
rounds: ≈ 112 GB with speculation vs ≈ 215 GB for plain
decoding (1.92× less DRAM traffic; the 32k draft
vocabulary option reduces the MTP part further).

