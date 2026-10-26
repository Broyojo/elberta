#!/bin/sh
# Long context on the FPGA SoC: the cost model's agentic task reaches ~22k tokens of context.  A 21000-token
# prompt (ids.txt in this image), 16 greedy tokens: attention P.V over the KV length (21 KB of int8 per row)
# exceeds the 16 KB A buffer and runs as sequencer K chunks (NPU_CAPS_KSPLIT).  Token ids and timing as JSON,
# to compare with host emulation of the same command.
M=$(ls *.npullm | head -1)
echo "=== $M longctx"; time /bin/npu-llm $M --ids-file ids.txt -n ${N:-16} --ctx 22528 --json /tmp/long.json
echo "npu-llm exit $?"; cat /tmp/long.json; echo
