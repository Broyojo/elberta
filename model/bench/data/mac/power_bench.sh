#!/bin/bash
# Mac mini M4: MLX decode at 1 and 32 sequences, with timestamps, while powermetrics samples CPU and GPU power
cd ~/llm-bench; . venv/bin/activate
echo "idle $(date +%s)"; sleep 10
echo "b1_start $(date +%s)"
python -m mlx_lm benchmark --model models/mlx4 -p 64 -g 600 -b 1 -n 1 2>&1 | grep -E "Trial|Averages"
echo "b1_end $(date +%s)"; sleep 5
echo "b32_start $(date +%s)"
python -m mlx_lm benchmark --model models/mlx4 -p 64 -g 256 -b 32 -n 1 2>&1 | grep -E "Trial|Averages"
echo "b32_end $(date +%s)"
echo MAC_POWER_DONE
