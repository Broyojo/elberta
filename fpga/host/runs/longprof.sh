#!/bin/sh
# longctx.sh with the per-descriptor NPU profile of the decode steps only (NL_HWPROF_GRAPHS: the 21000-token prefill
# runs whole, every greedy decode step one descriptor per npu.exec), printed as CSV for fpga/host/prof_analyze.py.
M=$(ls *.npullm | head -1)
echo "=== $M longctx profiled"
export NL_HWPROF=/tmp/prof.csv NL_HWPROF_GRAPHS='step_B1_T1_m*'  # (busybox has no env applet)
time /bin/npu-llm $M --ids-file ids.txt -n ${N:-16} --ctx 22528 --json /tmp/long.json
echo "npu-llm exit $?"; cat /tmp/long.json; echo
echo "=== prof.csv begin"; cat /tmp/prof.csv; echo "=== prof.csv end"
