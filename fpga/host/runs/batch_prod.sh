#!/bin/sh
# Batched decode with the headline's production numerics (fp16 DeltaNet state and attention scores, INT4 KV): greedy at
# B = 1, 4, 16 and MTP with 2 drafts at B = 4, 16 (the multi-agent operating point), N tokens per sequence; stats as
# JSON for the performance model's batch scaling (model/fpga_calib.py).
M=$(ls *.npullm | head -1)
N=${N:-12}
X="--gdn-state f16 --attn-scores f16 --kv int4"
cat > /tmp/prompts.txt <<'P'
Explain in two sentences why on-device language models are useful.
List three steps to debug a failing unit test.
Write a short shell command that counts the lines in all Python files.
What is the capital of Australia, and why was it chosen?
P
for B in 1 4 16; do
  rm -f /tmp/b.json; echo "=== $M batch $B greedy"
  /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $B -n $N --ctx 2048 $X --json /tmp/b.json; cat /tmp/b.json; echo
done
for B in 4 16; do
  rm -f /tmp/b.json; echo "=== $M batch $B mtp k=2"
  /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $B -n $N --ctx 2048 --spec mtp --k 2 $X --json /tmp/b.json; cat /tmp/b.json; echo
done
