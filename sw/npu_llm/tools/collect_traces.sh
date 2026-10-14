#!/bin/bash
# Descriptor traces for the performance model (host emulation; tracing functional model).
#   tools/collect_traces.sh <name> <model.npullm> [qwen]
# -> runs/traces/<name>/{prefill64,decode_ctx32,decode_ctx1k,mtp_k3,mtp_k3_dv32k,ngram_k4,batch4}/*.json
set -eu
cd "$(dirname "$0")/.."
name=$1; model=$2; kind=${3:-}
T=${THREADS:-48}
export OMP_NUM_THREADS=$T
out=runs/traces/$name
rm -rf "$out"; mkdir -p "$out"
P="Explain the difference between a process and a thread in an operating system."
L=tools/data/long_prompt.txt
run() { echo "+ $*"; ./build/npu-llm "$model" "$@" -q | grep -E "^trace|^prompt|^spec" || true; }
# first 64-token prefill chunk
run --prompt-file tools/data/prompt_100w.txt -n 1 --trace-dir $out/prefill64 --trace-max 1
# decode steps at a short and a ~1.3k-token context
run --prompt "$P" --chat -n 3 --trace-dir $out/decode_ctx32 --trace-skip-prefill --trace-tokens 2
run --prompt-file tools/data/prompt_1k.txt -n 3 --ctx 2048 --trace-dir $out/decode_ctx1k --trace-skip-prefill --trace-tokens 2
# speculative rounds
if [ "$kind" = qwen ]; then
  run --prompt "$P" --chat -n 10 --spec mtp --k 3 --trace-dir $out/mtp_k3 --trace-skip-prefill --trace-tokens 8
  run --prompt "$P" --chat -n 10 --spec mtp --k 3 --draft-vocab 32768 --trace-dir $out/mtp_k3_dv32k --trace-skip-prefill --trace-tokens 8
fi
run --prompt "$P" --chat -n 10 --spec ngram --k 4 --trace-dir $out/ngram_k4 --trace-skip-prefill --trace-tokens 6
# batched decode, 4 sequences (4 prefill runs + 2 decode steps traced)
head -4 tools/data/spec_prompts.txt > runs/traces/p4.txt
run --prompts-file runs/traces/p4.txt --chat --batch 4 -n 3 --trace-dir $out/batch4 --trace-max 6
