#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Regenerate GEMM switching activity (SAIF) from the engine testbench on the current RTL, then a
# clock-gated DC run at 1 GHz annotated with it.   run_gemm_activity.sh [tag]   (on eic)
set -e
source $HOME/opt/miniforge3/etc/profile.d/conda.sh; cd $HOME/work/chipyard; source env.sh >/dev/null
cd ~/edge-llm-soc/npu/rtl/unit
flock $HOME/.npu_sbt.lock make ENGINE=gemm PARAMS="2 4 4 8" OUT=out/gemm_trace TRACE=1 all > /dev/null
P=$HOME/work/power2; mkdir -p $P
V2S=${SNPS_TOOLS:?set SNPS_TOOLS to the Synopsys tools root}/syn/T-2022.03-SP3/bin/vcd2saif
for w in gemv:perf_1x512x2048 prefill:perf_16x512x2048; do
  n=${w%%:*}; c=${w#*:}
  out/gemm_trace/tb vectors/gemm_perf.tests +vcd=$P/gemm_$n.vcd +vcdcase=$c +bw=0.5 +lat=100 | grep "$c"
  $V2S -input $P/gemm_$n.vcd -output $P/gemm_$n.saif > $P/gemm_$n.v2s.log 2>&1
  rm -f $P/gemm_$n.vcd
done
cd ~/edge-llm-soc/npu/syn
SYN_FAST=1 SYN_GATE_CLOCK=1 SYN_SAIFS="gemv:$P/gemm_gemv.saif prefill:$P/gemm_prefill.saif" bash run_syn.sh gemm "2 4 4 8" 1.0 ${1:-gemm_m2n4_pp}
grep "Critical Path Slack" out/${1:-gemm_m2n4_pp}/dc/qor.rpt
