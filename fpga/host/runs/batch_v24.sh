#!/bin/sh
# The board checks left open on October 31 (socperf_v16, linux-v24, Qwen3.5-9B production numerics, batched MTP): k = 4, the
# headline's draft length, with a profile (the chunk's T x T factors by recurrence and sweep: cycles per row against the
# model's estimates), then k = 1 with the dot products over 4 pairs per batch entry against one (NL_DOTS_GROUP=1), where a
# pair fits one row tile of the 4 x 8 tile.  The initramfs has no env: variables are exported in a subshell.
M=$(ls *.npullm | head -1)
N=${N:-12}
X="--gdn-state f16 --attn-scores f16 --kv int4"
cat > /tmp/prompts.txt <<'P'
Explain in two sentences why on-device language models are useful.
List three steps to debug a failing unit test.
Write a short shell command that counts the lines in all Python files.
What is the capital of Australia, and why was it chosen?
P
prof() {  # batch, env, tag, k
  echo "=== $M batch $1 mtp k=$4 profiled $2"
  ( export $2 NL_HWPROF=/tmp/p$1$3.csv NL_HWPROF_GRAPHS="step_B$1_T*,mtpb_*,gdn_fixup_*,gdn_flush_*"; /bin/npu-llm $M \
    --prompts-file /tmp/prompts.txt --chat --batch $1 -n 8 --ctx 2048 --spec mtp --k $4 $X --json /tmp/p$1$3.json )
  cat /tmp/p$1$3.json; echo
  echo "=== prof.csv begin batch $1$3"; cat /tmp/p$1$3.csv; echo "=== prof.csv end"
}
run() {  # batch, env, tag, k
  echo "=== $M batch $1 mtp k=$4 $2"
  ( export $2; /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k $4 $X --json /tmp/b$1$3.json )
  cat /tmp/b$1$3.json; echo
}
prof 16 "NL_X=1" "" 4
run 4 "NL_X=1" "" 4
run 16 "NL_X=1" "" 4
run 32 "NL_X=1" "" 4
prof 16 "NL_X=1" G 1
prof 16 "NL_DOTS_GROUP=1" N 1
run 32 "NL_X=1" G 1
run 32 "NL_DOTS_GROUP=1" N 1
