#!/bin/sh
# Per-descriptor profile of batched MTP decode (2 drafts) of Qwen3.5-9B with the production numerics, B = 4 and 16:
# the verify graph (B x 3 rows), the batched draft graph and the DeltaNet fix-up, against the performance model's
# multi-agent step (model/fpga_calib.py). N tokens per sequence.
M=$(ls *.npullm | head -1)
N=${N:-8}
X="--gdn-state f16 --attn-scores f16 --kv int4"
cat > /tmp/prompts.txt <<'P'
Explain in two sentences why on-device language models are useful.
List three steps to debug a failing unit test.
Write a short shell command that counts the lines in all Python files.
What is the capital of Australia, and why was it chosen?
P
for B in 4 16; do
  echo "=== $M batch $B mtp k=2 profiled"
  NL_HWPROF=/tmp/p$B.csv NL_HWPROF_GRAPHS="step_B${B}_T3_m*,mtpb_*,gdn_fixup_*" /bin/npu-llm $M --prompts-file /tmp/prompts.txt \
    --chat --batch $B -n $N --ctx 2048 --spec mtp --k 2 $X --json /tmp/p$B.json; cat /tmp/p$B.json; echo
  echo "=== prof.csv begin batch $B"; cat /tmp/p$B.csv; echo "=== prof.csv end"
done
