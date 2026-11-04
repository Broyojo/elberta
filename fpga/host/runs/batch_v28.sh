#!/bin/sh
# socperf_v17 + linux-v28: npu-llm --shared-prefix on the board.  Qwen3.5-9B production numerics, 16 sequences sharing a
# 450-word context (shp_prompts.txt, in the image), batched MTP k = 3: the prefix read once (512 positions) against not.
# Texts equal to fp32 rounding; the step cycles show the KV bytes saved at this short context.
M=$(ls *.npullm | head -1)
X="--gdn-state f16 --attn-scores f16 --kv int4"
for S in 0 512; do
  echo "=== $M batch 16 mtp k=3 --shared-prefix $S"
  /bin/npu-llm $M --prompts-file /models/shp_prompts.txt --chat --batch 16 -n 12 --ctx 2048 --spec mtp --k 3 $X \
    --shared-prefix $S --json /tmp/s$S.json 2>&1 | grep -vE "^(tiles|engines):"
  cat /tmp/s$S.json; echo
done
