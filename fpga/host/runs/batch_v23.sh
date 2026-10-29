#!/bin/sh
# Board check of npu-llm --dn-lazy-r 4 (three DeltaNet updates pending, folded with the fourth) against R = 2
# (socperf_v16, linux-v23), Qwen3.5-9B production
# numerics, batched MTP k = 2 (the initramfs has no env: variables are exported in a subshell): profiles at B = 16 (R = 4, R = 2), then B = 16 / 32 both ways.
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
  echo "=== $M batch $1 mtp k=2 profiled $4"
  ( export $2 NL_HWPROF=/tmp/p$1$3.csv NL_HWPROF_GRAPHS="step_B$1_T3_m*,mtpb_*,gdn_fixup_*,gdn_flush_*"; /bin/npu-llm $M \
    --prompts-file /tmp/prompts.txt --chat --batch $1 -n 8 --ctx 2048 --spec mtp --k 2 $X $4 --json /tmp/p$1$3.json )
  cat /tmp/p$1$3.json; echo
  echo "=== prof.csv begin batch $1$3"; cat /tmp/p$1$3.csv; echo "=== prof.csv end"
}
run() {
  echo "=== $M batch $1 mtp k=2 $4"
  ( export $2; /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k 2 $X $4 --json /tmp/b$1$3.json )
  cat /tmp/b$1$3.json; echo
}
prof 16 "NL_X=1" "" "--dn-lazy-r 4"
prof 16 "NL_X=1" N "--dn-lazy-r 2"
run 16 "NL_X=1" "" "--dn-lazy-r 4"
run 32 "NL_X=1" "" "--dn-lazy-r 4"
run 16 "NL_X=1" N "--dn-lazy-r 2"
run 32 "NL_X=1" N "--dn-lazy-r 2"
