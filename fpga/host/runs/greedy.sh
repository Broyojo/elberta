#!/bin/sh
# The model in this image on the FPGA SoC, for models without an MTP head (Gemma 4): greedy chat generation, then a
# shorter profiled greedy run (NL_HWPROF, one npu.exec per descriptor; the CSV between markers)
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-32}
PROF_N=${PROF_N:-8}
echo "=== $M greedy"; time /bin/npu-llm $M --prompt "$P" --chat -n $N --json /tmp/greedy.json; cat /tmp/greedy.json; echo
echo "=== $M greedy profiled"
NL_HWPROF=/tmp/prof.csv /bin/npu-llm $M --prompt "$P" --chat -n $PROF_N --json /tmp/prof.json; echo "npu-llm exit $?"; cat /tmp/prof.json; echo
echo "=== prof.csv begin"; cat /tmp/prof.csv; echo "=== prof.csv end"
