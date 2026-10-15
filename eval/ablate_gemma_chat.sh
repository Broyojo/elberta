#!/bin/bash
# Gemma 4 12B A8/KV8 component ablation on chat transcripts (3 windows, KLD vs fp32).
# Pauses the lane-A python (pid $1) meanwhile to stay within the thread budget.
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$HOME/opt/chipenv/lib
PY=$HOME/opt/chipenv/bin/python
kill -STOP $1
C=$(seq -s, 2 4 62)
for p in qk v p; do
  NPU_DATA=chat NPU_KV8_PARTS=$p taskset -c $C $PY debug_cfg.py gemma4-12b 24 3 16 w16_a16_kv8 2>&1 | grep DEBUG | sed "s/^/parts=$p /"
done
NPU_DATA=chat taskset -c $C $PY debug_cfg.py gemma4-12b 24 3 16 w16_a8_kv16 w16_a16_kv8 2>&1 | grep DEBUG
for t in q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj down_proj,q_proj,k_proj,v_proj,gate_proj,up_proj down_proj,o_proj,gate_proj,up_proj down_proj,o_proj,q_proj,k_proj,v_proj; do
  NPU_DATA=chat NPU_SKIP=$t taskset -c $C $PY debug_cfg.py gemma4-12b 24 3 16 w16_a8_kv16 2>&1 | grep DEBUG | sed "s/^/skip=$t /"
done
kill -CONT $1
