#!/bin/sh
# Qwen3.5-9B (the headline model) on the FPGA SoC with the production numerics: greedy with fp32 and with fp16
# DeltaNet state + fp16 attention scores, MTP k = 3 with the latter, then profiled greedy decodes (per-descriptor NPU
# counters, CSV) in both modes, for the performance model's 9B calibration.
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-24}
echo "=== $M greedy f32"; /bin/npu-llm $M --prompt "$P" --chat -n $N --json /tmp/g.json; cat /tmp/g.json; echo
echo "=== $M greedy f16s"; /bin/npu-llm $M --prompt "$P" --chat -n $N --gdn-state f16 --attn-scores f16 --json /tmp/g.json; cat /tmp/g.json; echo
echo "=== $M mtp k=3 f16s"; /bin/npu-llm $M --prompt "$P" --chat -n $N --spec mtp --k 3 --gdn-state f16 --attn-scores f16 --json /tmp/m.json; cat /tmp/m.json; echo
for S in f32 f16s; do
  X=""; [ $S = f16s ] && X="--gdn-state f16 --attn-scores f16"
  echo "=== $M greedy profiled $S"
  NL_HWPROF=/tmp/prof_$S.csv NL_HWPROF_GRAPHS='step_B1_T1_m*' /bin/npu-llm $M --prompt "$P" --chat -n 8 $X --json /tmp/p.json; cat /tmp/p.json; echo
  echo "=== prof.csv begin $S"; cat /tmp/prof_$S.csv; echo "=== prof.csv end"
done
