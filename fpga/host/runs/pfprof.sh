#!/bin/sh
# Prefill profile: ids_prefill.txt (the first 4096 ids of the long-context prompt, cut on the host: this busybox has
# no tr / sed), 2 greedy tokens, with the per-descriptor NPU profile of the 64-token prefill chunk graph only
# (NL_HWPROF_GRAPHS), printed as CSV (fpga/host/prof_analyze.py --graph _T64_).  Prefill NPU counters in the JSON.
M=$(ls *.npullm | head -1)
echo "=== $M prefill profiled"
export NL_HWPROF=/tmp/prof.csv NL_HWPROF_GRAPHS='step_B1_T64_m*'
time /bin/npu-llm $M --ids-file ids_prefill.txt -n 2 --ctx 4608 --json /tmp/pf.json
echo "npu-llm exit $?"; cat /tmp/pf.json; echo
echo "=== prof.csv begin"; cat /tmp/prof.csv; echo "=== prof.csv end"
