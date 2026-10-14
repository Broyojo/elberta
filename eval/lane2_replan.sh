#!/bin/bash
# Re-plan of the Gemma lane: finish the running GPTQ wikitext config, then prioritise in-distribution
# (chat transcript) KLD and the QAT checkpoint.
cd "$(dirname "$0")"
until grep -q "gemma4-12b w4-gptq_a8_kv8: ppl" runs/lane2.log; do sleep 30; done
kill 3250219
sleep 5
exec bash run_all.sh 2 \
  chat:gemma4-12b:24:fp32,w4-gptq_a8_kv8,w8_a8_kv8,w16_a8_kv8,w4-rtn_a8_kv8,w4-gptq_a16_kv16 \
  chat:gemma4-12b-qat:24:fp32,w4-qat_a8_kv8_lm4,w4-qat_a16_kv16_lm4:gemma4-12b \
  ppl:gemma4-12b-qat:40:fp32,w4-qat_a8_kv8_lm4:gemma4-12b \
  ppl:gemma4-12b:40:w8_a8_kv8,w16_a8_kv8,w4-rtn_a8_kv8
