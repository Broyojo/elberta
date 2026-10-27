#!/bin/sh
# longctx.sh with the V cache transposed (--v-layout nk): on this tile a K x N V row of a 32-column n-group is half a
# line, and at 21k tokens one head's V misses the L2, so the K x N P.V streams at the cold rate (~12 B/cycle); N x K
# rows are whole lines (test_pv: 61.9 B/cycle).  Token ids and timing as JSON.
M=$(ls *.npullm | head -1)
echo "=== $M longctx v-layout nk"; time /bin/npu-llm $M --ids-file ids.txt -n ${N:-16} --ctx 22528 --v-layout nk --json /tmp/long.json
echo "npu-llm exit $?"; cat /tmp/long.json; echo
