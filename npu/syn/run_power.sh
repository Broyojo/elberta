#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# run_power.sh <syn-tag> <top> <vcd> <out-name>   (clock period from the syn run, default 1.0 ns)
set -e
TAG=$1; TOP=$2; VCD=$3; NAME=$4; CLK=${5:-1.0}
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
export VCS_HOME=${SNPS_TOOLS:?set SNPS_TOOLS to the Synopsys tools root}/vcs/V-2023.12-SP2-1
OUT=$HOME/edge-llm-soc/npu/syn/out/$TAG/power
mkdir -p $OUT
${SNPS_TOOLS:?set SNPS_TOOLS to the Synopsys tools root}/syn/T-2022.03-SP3/bin/vcd2saif -input $VCD -output $OUT/$NAME.saif > $OUT/$NAME.vcd2saif.log 2>&1
cd $OUT
PWR_TOP=$TOP PWR_NETLIST=$HOME/edge-llm-soc/npu/syn/out/$TAG/dc/$TOP.netlist.v PWR_SAIF=$OUT/$NAME.saif \
PWR_INST=TOP/$TOP PWR_CLK_NS=$CLK PWR_OUT=$OUT/$NAME \
  ${SNPS_TOOLS:?set SNPS_TOOLS to the Synopsys tools root}/syn/T-2022.03-SP3/bin/dc_shell -f $HOME/edge-llm-soc/npu/syn/power.tcl > $OUT/$NAME.dc.log 2>&1
grep -E "Total Dynamic Power|Cell Leakage Power|Total  " $OUT/$NAME.power.rpt | head
