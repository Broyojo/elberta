#!/bin/bash
# ablation of Gemma A8/KV8 sensitivity (1 window, KLD vs fp32)
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$HOME/opt/chipenv/lib
PY=$HOME/opt/chipenv/bin/python
for p in qk v p; do
  NPU_KV8_PARTS=$p $PY debug_cfg.py gemma4-12b 40 1 12 w16_a16_kv8 2>&1 | grep DEBUG | sed "s/^/parts=$p /"
done
for t in q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj down_proj,q_proj,k_proj,v_proj,gate_proj,up_proj down_proj,o_proj,gate_proj,up_proj; do
  NPU_SKIP=$t $PY debug_cfg.py gemma4-12b 40 1 12 w16_a8_kv16 2>&1 | grep DEBUG | sed "s/^/skip=$t /"
done
