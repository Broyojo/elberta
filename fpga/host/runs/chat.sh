#!/bin/sh
# The model in this image (one *.npullm) on the FPGA SoC: greedy chat generation, then MTP speculative decoding;
# stats (incl. generated token ids) as JSON, to compare with host emulation of the same prompt.  Then (PROF_N > 0)
# a shorter greedy run with the per-descriptor NPU profile (NL_HWPROF, one npu.exec per descriptor), printed as CSV.
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-32}
PROF_N=${PROF_N:-16}
echo "=== $M greedy"; time /bin/npu-llm $M --prompt "$P" --chat -n $N --json /tmp/greedy.json; cat /tmp/greedy.json; echo
echo "=== $M mtp k=3"; time /bin/npu-llm $M --prompt "$P" --chat -n $N --spec mtp --k 3 --json /tmp/mtp.json; cat /tmp/mtp.json; echo
if [ "$PROF_N" -gt 0 ]; then
  echo "=== $M greedy profiled"
  NL_HWPROF=/tmp/prof.csv /bin/npu-llm $M --prompt "$P" --chat -n $PROF_N --json /tmp/prof.json; cat /tmp/prof.json; echo
  echo "=== prof.csv begin"; cat /tmp/prof.csv; echo "=== prof.csv end"
fi
