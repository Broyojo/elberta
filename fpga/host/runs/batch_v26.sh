#!/bin/sh
# Per-descriptor profiles at the headline's draft length, k = 3, B = 16 and 32 (socperf_v17, linux-v25; NL_HWPROF runs
# whole VEC ops on one engine), for the model's per-category calibration.  The initramfs has no env: variables are
# exported in a subshell.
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
prof 16 "NL_X=1" "" 3
prof 32 "NL_X=1" "" 3
