#!/bin/sh
# socperf_v17 (two VXU engines) + linux-v25: Qwen3.5-9B production numerics, batched MTP at the headline's k = 3, with the
# VEC ops split over both engines (npu-llm's default from the capability word) against one (NL_VXU_ENGINES=1).
# Same tokens expected; the step cycles give the engines' speed-up on real work.  The initramfs has no env: variables are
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
run() {  # batch, env, tag, k
  echo "=== $M batch $1 mtp k=$4 $2"
  ( export $2 NL_TILES_VERBOSE=1; /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k $4 $X --json /tmp/b$1$3.json 2>&1 | grep -vE "^(tiles|engines): (prefill|mtp|gdn|copy|kv)" )
  cat /tmp/b$1$3.json; echo
}
for B in 4 16 32; do
  run $B "NL_VXU_ENGINES=1" E1 3
  run $B "NL_X=1" E2 3
done
