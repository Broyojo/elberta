#!/bin/bash
# Mac mini M4 16 GB: Qwen3.5-9B 4-bit decode throughput, 1-32 concurrent sequences (512-token prompts, 128 generated)
cd ~/llm-bench
while ! grep -q SETUP_DONE setup.log; do sleep 20; grep -q -i error setup.log && exit 1; done
. venv/bin/activate
G=$(ls models/gguf/*Q4_K_M*.gguf | head -1)
echo "== llama.cpp llama-bench (batch 1, tg128 at depth 0 and 4096)"
./llama.cpp/build/bin/llama-bench -m "$G" -ngl 99 -fa 1 -p 512 -n 128 -d 0,4096 -r 3 -o md
echo "== llama.cpp llama-batched-bench (aggregate decode t/s at 1-32 sequences)"
./llama.cpp/build/bin/llama-batched-bench -m "$G" -ngl 99 -fa on -c 24576 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,2,4,8,16,32
for B in 1 2 4 8 16 32; do
  echo "== mlx-lm benchmark batch $B"
  python -m mlx_lm benchmark --model models/mlx4 -p 512 -g 128 -b $B -n 2 2>&1 | tail -4
done
echo BENCH_DONE
