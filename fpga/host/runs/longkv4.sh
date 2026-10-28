#!/bin/sh
# The INT4 KV cache at long context: the 21k-token prompt of longctx.sh, decode with INT8 KV (V transposed, as
# longnk.sh), with INT4 KV (rotated; V in K x N layout), and with INT4 KV + the production fp16 state / scores.
# Token ids and timing as JSON.
M=$(ls *.npullm | head -1)
for X in "--v-layout nk" "--kv int4" "--kv int4 --gdn-state f16 --attn-scores f16"; do
  echo "=== $M longctx $X"; time /bin/npu-llm $M --ids-file ids.txt -n ${N:-16} --ctx 22528 $X --json /tmp/long.json
  echo "npu-llm exit $?"; cat /tmp/long.json; echo
done
