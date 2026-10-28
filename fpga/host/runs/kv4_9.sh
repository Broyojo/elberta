#!/bin/sh
# Qwen3.5-9B with the INT4 KV cache (npu-llm --kv int4: Hadamard-rotated q / k / v, K int4 per 32 of head_dim, V int4
# per token) on top of the production numerics (fp16 DeltaNet state + fp16 attention scores): greedy, MTP k = 3, and a
# profiled greedy decode (per-descriptor NPU counters) for the performance model's q4r cost.
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-24}
X="--gdn-state f16 --attn-scores f16 --kv int4"
echo "=== $M greedy f16s kv4"; /bin/npu-llm $M --prompt "$P" --chat -n $N $X --json /tmp/g.json; cat /tmp/g.json; echo
echo "=== $M mtp k=3 f16s kv4"; /bin/npu-llm $M --prompt "$P" --chat -n $N --spec mtp --k 3 $X --json /tmp/m.json; cat /tmp/m.json; echo
echo "=== $M greedy profiled f16s kv4"
NL_HWPROF=/tmp/prof.csv NL_HWPROF_GRAPHS='step_B1_T1_m*' /bin/npu-llm $M --prompt "$P" --chat -n 8 $X --json /tmp/p.json; cat /tmp/p.json; echo
echo "=== prof.csv begin f16s_kv4"; cat /tmp/prof.csv; echo "=== prof.csv end"
