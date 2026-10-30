#!/bin/sh
# Board check of the headline's draft length: batched MTP with k = 4 (T = 5 rows padded to TD = 8) on socperf_v16 +
# linux-v23, Qwen3.5-9B production
# numerics, batched MTP k = 4 (the initramfs has no env: variables are exported in a subshell): a profile at B = 16, then B = 4 / 16 / 32.
M=$(ls *.npullm | head -1)
N=${N:-12}
X="--gdn-state f16 --attn-scores f16 --kv int4"
cat > /tmp/prompts.txt <<'P'
Explain in two sentences why on-device language models are useful.
List three steps to debug a failing unit test.
Write a short shell command that counts the lines in all Python files.
What is the capital of Australia, and why was it chosen?
P
prof() {
  echo "=== $M batch $1 mtp k=4 profiled $4"
  ( export $2 NL_HWPROF=/tmp/p$1$3.csv NL_HWPROF_GRAPHS="step_B$1_T5_m*,mtpb_*,gdn_fixup_*,gdn_flush_*"; /bin/npu-llm $M \
    --prompts-file /tmp/prompts.txt --chat --batch $1 -n 8 --ctx 2048 --spec mtp --k 4 $X $4 --json /tmp/p$1$3.json )
  cat /tmp/p$1$3.json; echo
  echo "=== prof.csv begin batch $1$3"; cat /tmp/p$1$3.csv; echo "=== prof.csv end"
}
run() {
  echo "=== $M batch $1 mtp k=4 $4"
  ( export $2; /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k 4 $X $4 --json /tmp/b$1$3.json )
  cat /tmp/b$1$3.json; echo
}
prof 16 "NL_X=1" "" ""
run 4 "NL_X=1" "" ""
run 16 "NL_X=1" "" ""
run 32 "NL_X=1" "" ""
