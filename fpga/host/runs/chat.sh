#!/bin/sh
# The model in this image (one *.npullm) on the FPGA SoC: greedy chat generation, then MTP speculative decoding;
# stats (incl. generated token ids) as JSON, to compare with host emulation of the same prompt
M=$(ls *.npullm | head -1)
P="Explain in two sentences why on-device language models are useful."
N=${N:-32}
echo "=== $M greedy"; time /bin/npu-llm $M --prompt "$P" --chat -n $N --json /tmp/greedy.json; cat /tmp/greedy.json; echo
echo "=== $M mtp k=3"; time /bin/npu-llm $M --prompt "$P" --chat -n $N --spec mtp --k 3 --json /tmp/mtp.json; cat /tmp/mtp.json; echo
