#!/bin/sh
# Batched MTP speculative decode (2 drafts) of Qwen3.5-9B with the headline's production numerics (fp16 state and
# scores, INT4 KV): B = 4 and 16 with the full draft head, B = 16 with the 32k-token draft head the cost model
# assumes, then B = 32 (the headline's 32 agents); N tokens per sequence, stats as JSON (model/fpga_calib.py).
M=$(ls *.npullm | head -1)
N=${N:-12}
X="--gdn-state f16 --attn-scores f16 --kv int4"
cat > /tmp/prompts.txt <<'P'
Explain in two sentences why on-device language models are useful.
List three steps to debug a failing unit test.
Write a short shell command that counts the lines in all Python files.
What is the capital of Australia, and why was it chosen?
P
run() {
  rm -f /tmp/b.json; echo "=== $M batch $1 mtp k=2 $2"
  /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k 2 $X $2 --json /tmp/b.json
  cat /tmp/b.json; echo
}
run 4
run 16
run 16 "--draft-vocab 32768"
run 32
