#!/bin/sh
# The chunk's dot products over 4 pairs per batch entry where they should pay on the board's 4 x 8 tile: k = 1 (T = TD = 2:
# a pair's 4 rows fit one row tile, as on the headline's 16-row tile) on socperf_v16 + linux-v23, default against
# NL_DOTS_GROUP=1, Qwen3.5-9B production
# numerics, batched MTP k = 1 (the initramfs has no env: variables are exported in a subshell): profiles at B = 16, then B = 16 / 32 both ways.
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
  echo "=== $M batch $1 mtp k=1 profiled $4"
  ( export $2 NL_HWPROF=/tmp/p$1$3.csv NL_HWPROF_GRAPHS="step_B$1_T2_m*,mtpb_*,gdn_fixup_*,gdn_flush_*"; /bin/npu-llm $M \
    --prompts-file /tmp/prompts.txt --chat --batch $1 -n 8 --ctx 2048 --spec mtp --k 1 $X $4 --json /tmp/p$1$3.json )
  cat /tmp/p$1$3.json; echo
  echo "=== prof.csv begin batch $1$3"; cat /tmp/p$1$3.csv; echo "=== prof.csv end"
}
run() {
  echo "=== $M batch $1 mtp k=1 $4"
  ( export $2; /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k 1 $X $4 --json /tmp/b$1$3.json )
  cat /tmp/b$1$3.json; echo
}
prof 16 "NL_X=1" "" ""
prof 16 "NL_DOTS_GROUP=1" N ""
run 16 "NL_X=1" "" ""
run 32 "NL_X=1" "" ""
run 16 "NL_DOTS_GROUP=1" N ""
run 32 "NL_DOTS_GROUP=1" N ""
