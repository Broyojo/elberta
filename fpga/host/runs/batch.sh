#!/bin/sh
# Batched decode on the FPGA SoC (the multi-agent operating point): B independent chat sequences decoded together,
# one npu.exec per step for all of them; B = 1, 4, 16, N tokens each, stats as JSON (tokens to compare with host
# emulation of the same command); CTX = KV capacity per sequence (16 sequences of a 12B model need a small one in 4 GB)
M=$(ls *.npullm | head -1)
N=${N:-16}
cat > /tmp/prompts.txt <<'P'
Explain in two sentences why on-device language models are useful.
List three steps to debug a failing unit test.
Write a short shell command that counts the lines in all Python files.
What is the capital of Australia, and why was it chosen?
P
for B in ${BATCHES:-1 4 16}; do
  echo "=== $M batch $B"
  time /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $B -n $N --ctx ${CTX:-4096} --json /tmp/b$B.json; cat /tmp/b$B.json; echo
done
