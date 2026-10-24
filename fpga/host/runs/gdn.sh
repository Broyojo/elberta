#!/bin/sh
# Gated-DeltaNet recurrence mappings on the FPGA SoC: the same greedy chat run (N tokens) with the MXU mapping (state
# GEMMs) and the fused VXU program (one GDN_STEP per token), each with the per-descriptor NPU profile (NL_HWPROF)
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-16}
for g in mxu vxu; do
  echo "=== $M greedy gdn=$g"
  NL_HWPROF=/tmp/prof_$g.csv /bin/npu-llm $M --prompt "$P" --chat -n $N --gdn $g --json /tmp/$g.json; cat /tmp/$g.json; echo
  echo "=== prof.csv begin $g"; cat /tmp/prof_$g.csv; echo "=== prof.csv end"
done
