#!/bin/sh
# npu-llm's newer kernels on the FPGA SoC (one *.npullm in the image): speculative verify grouped per KV head and the
# fused causal softmax + P' quantiser (NPU_V_SOFTMAX_PQ2_CAUSAL, also in prefill), and the Gated-DeltaNet state in
# fp16 (--gdn-state f16: fp16 GEMM B operand and accumulate).  Greedy and MTP k = 3 with fp32 and fp16 state, n-gram
# k = 3 with fp16 state, greedy / MTP with fp16 state and fp16 attention scores, token ids as JSON for comparison with host emulation; then a profiled greedy decode with
# each state format (per-descriptor NPU counters, CSV) to measure the DeltaNet recurrence.
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-32}
for S in f32 f16; do
  echo "=== $M greedy state $S"; /bin/npu-llm $M --prompt "$P" --chat -n $N --gdn-state $S --json /tmp/g.json; cat /tmp/g.json; echo
  echo "=== $M mtp k=3 state $S"; /bin/npu-llm $M --prompt "$P" --chat -n $N --spec mtp --k 3 --gdn-state $S --json /tmp/m.json; cat /tmp/m.json; echo
done
echo "=== $M ngram k=3 state f16"; /bin/npu-llm $M --prompt "$P" --chat -n $N --spec ngram --k 3 --gdn-state f16 --json /tmp/n.json; cat /tmp/n.json; echo
echo "=== $M greedy state f16 scores f16"; /bin/npu-llm $M --prompt "$P" --chat -n $N --gdn-state f16 --attn-scores f16 --json /tmp/g.json; cat /tmp/g.json; echo
echo "=== $M mtp k=3 state f16 scores f16"; /bin/npu-llm $M --prompt "$P" --chat -n $N --spec mtp --k 3 --gdn-state f16 --attn-scores f16 --json /tmp/m.json; cat /tmp/m.json; echo
for S in f32 f16 f16s; do
  X="--gdn-state ${S%s}"; [ $S = f16s ] && X="$X --attn-scores f16"
  echo "=== $M greedy profiled $S"
  NL_HWPROF=/tmp/prof_$S.csv NL_HWPROF_GRAPHS='step_B1_T1_m*' /bin/npu-llm $M --prompt "$P" --chat -n 16 $X --json /tmp/p.json; cat /tmp/p.json; echo
  echo "=== prof.csv begin $S"; cat /tmp/prof_$S.csv; echo "=== prof.csv end"
done
