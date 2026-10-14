#!/bin/bash
# wait for the in-flight 4B config (pid $1) to log its result, stop it, then run lane steps
cd "$(dirname "$0")"
until grep -q "qwen3.5-4b w16_a8_kv8: ppl" runs/lane0.log || ! kill -0 $1 2>/dev/null; do sleep 30; done
kill $1 2>/dev/null; sleep 5
shift
exec bash run_all.sh "$@"
