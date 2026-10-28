#!/bin/sh
# Board check of the DeltaNet verify as npu-llm runs it since October 28 (linux-v19: the two-GEMM chunk, the conv
# batched over the sequences, NPU_GF_A_KM when the NPU reports it) and of --dn-lazy, Qwen3.5-9B production numerics,
# batched MTP k = 2: per-descriptor profiles at B = 16 (default, --dn-lazy), then measurements at B = 4 / 16 / 32
# (default) and 16 / 32 (--dn-lazy).  The initramfs has no rm: every block prints its run's "prompt N tok" line.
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
  echo "=== $M batch $1 mtp k=2 profiled $2"
  NL_HWPROF=/tmp/p$1$3.csv NL_HWPROF_GRAPHS="step_B$1_T3_m*,mtpb_*,gdn_fixup_*,gdn_flush_*" /bin/npu-llm $M \
    --prompts-file /tmp/prompts.txt --chat --batch $1 -n 8 --ctx 2048 --spec mtp --k 2 $X $2 --json /tmp/p$1$3.json
  cat /tmp/p$1$3.json; echo
  echo "=== prof.csv begin batch $1$3"; cat /tmp/p$1$3.csv; echo "=== prof.csv end"
}
run() {
  echo "=== $M batch $1 mtp k=2 $2"
  /bin/npu-llm $M --prompts-file /tmp/prompts.txt --chat --batch $1 -n $N --ctx 2048 --spec mtp --k 2 $X $2 --json /tmp/b$1$3.json
  cat /tmp/b$1$3.json; echo
}
prof 16 "" ""
prof 16 "--dn-lazy" L
run 4 "" ""
run 16 "" ""
run 32 "" ""
run 16 "--dn-lazy" L
run 32 "--dn-lazy" L
