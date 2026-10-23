#!/bin/sh
# Qwen3.5-0.8B (W4A8 GPTQ-free q4 build) on the FPGA SoC: greedy chat generation, then MTP speculative decoding
M=qwen3.5-0.8b-q4.npullm
P="Explain in two sentences why on-device language models are useful."
time /bin/npu-llm $M --prompt "$P" --chat -n 32 --json /tmp/greedy.json; cat /tmp/greedy.json; echo
time /bin/npu-llm $M --prompt "$P" --chat -n 32 --spec mtp --k 3 --json /tmp/mtp.json; cat /tmp/mtp.json; echo
