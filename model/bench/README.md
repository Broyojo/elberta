# Measured reference devices

Qwen3.5-9B at 4 bits on hardware we own, to check `model/compare.py` and to compare our projected chip with measured
devices at matched conditions (one agent; 32 agents).

| Device | Engine | Script | Raw data |
|---|---|---|---|
| Mac mini M4, 16 GB | mlx-lm 0.32.2 (`mlx-community/Qwen3.5-9B-4bit`); llama.cpp cf6463a Metal (`unsloth/Qwen3.5-9B-GGUF` Q4_K_M) | `python -m mlx_lm benchmark`, `llama-bench`, `llama-batched-bench` | `data/mac/` (power: `sudo powermetrics --samplers cpu_power,gpu_power -i 1000`) |
| RTX 4090 (i9-9900K host) | vLLM 0.33.0 (`cyankiwi/Qwen3.5-9B-AWQ-4bit`: INT4 group 32, BF16 LM head), MTP speculation with 3 drafts | `vllm_bench.py` (96 real agent prompts, greedy, 256 tokens each) | `data/pc/` (GPU board power from `nvidia-smi`, CPU package power from Intel RAPL) |

`power_summary.py data --out data/summary.json` gives tokens/s, watts, J/token and $ per million tokens with the same
cost formula as the chip (3 years, 50 % utilization, $0.182/kWh), launch MSRPs (Mac mini M4 16 GB $599, RTX 4090
$1,599, with a basic host $2,299) and 15 W per system for what the power counters do not see (RAM, fans, PSU losses).

Throughput without power, all batch sizes (512-token prompts, 128 generated):

| Sequences | Mac mini M4, llama.cpp (tok/s) | Mac mini M4, MLX (tok/s) |
|---|---|---|
| 1 | 17.6 (llama-bench tg128: 18.1; 17.5 at 4k depth) | 21.1 |
| 2 | 28.4 | 40.9 |
| 4 | 49.9 | 64.9 |
| 8 | 84.9 | 66.2 |
| 16 | 95.9 | 86.5 |
| 32 | 108.8 | 144.5 |
