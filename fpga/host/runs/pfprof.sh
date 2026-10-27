#!/bin/sh
# Prefill profile: the first P (default 4096) ids of ids.txt (the long-context prompt), 2 greedy tokens, with the
# per-descriptor NPU profile of the 64-token prefill chunk graph only (NL_HWPROF_GRAPHS), printed as CSV
# (fpga/host/prof_analyze.py --graph _T64_).  Prefill NPU counters in the JSON (npu_prefill).
M=$(ls *.npullm | head -1)
tr ',' '\n' < ids.txt | head -${P:-4096} | tr '\n' ',' | sed 's/,$//' > /tmp/ids_p.txt
echo "=== $M prefill profiled ($(tr ',' '\n' < /tmp/ids_p.txt | wc -l) ids)"
export NL_HWPROF=/tmp/prof.csv NL_HWPROF_GRAPHS='step_B1_T64_m*'
time /bin/npu-llm $M --ids-file /tmp/ids_p.txt -n 2 --ctx 4608 --json /tmp/pf.json
echo "npu-llm exit $?"; cat /tmp/pf.json; echo
echo "=== prof.csv begin"; cat /tmp/prof.csv; echo "=== prof.csv end"
