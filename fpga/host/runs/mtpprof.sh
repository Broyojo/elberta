#!/bin/sh
# Per-descriptor profile of a speculative step (MTP k = 3) with the production numerics: the verify graph (T = 4 rows
# per sequence, grouped attention, rank-4 DeltaNet update) and the MTP draft graph, for the performance model's
# multi-agent (verify-dominated) step. Every model image in /models.
P="Explain in two sentences why on-device language models are useful."
for M in $(ls *.npullm); do
  X="--gdn-state f16 --attn-scores f16"
  echo "=== $M mtp k=3 profiled verify"
  NL_HWPROF=/tmp/pv.csv NL_HWPROF_GRAPHS='step_B1_T4_m*' /bin/npu-llm $M --prompt "$P" --chat -n 16 --spec mtp --k 3 $X --json /tmp/pv.json; cat /tmp/pv.json; echo
  echo "=== prof.csv begin verify"; cat /tmp/pv.csv; echo "=== prof.csv end"
  echo "=== $M mtp k=3 profiled draft"
  NL_HWPROF=/tmp/pd.csv NL_HWPROF_GRAPHS='mtp_*' /bin/npu-llm $M --prompt "$P" --chat -n 16 --spec mtp --k 3 $X --json /tmp/pd.json; cat /tmp/pd.json; echo
  echo "=== prof.csv begin draft"; cat /tmp/pd.csv; echo "=== prof.csv end"
done
