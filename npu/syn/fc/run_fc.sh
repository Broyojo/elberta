#!/bin/bash
# Place and route one block with Fusion Compiler, then sign off timing/power in PrimeTime.
#   run_fc.sh <top> "<rtl files>" <clk_ns> <clock port> <tag>
# Needs membership in the lab's EDA tools group (/tools/software).  Outputs in npu/syn/out/<tag>/fc.
set -e
TOP=$1; RTL=$2; CLK=$3; CLKP=$4; TAG=$5
REPO=$HOME/edge-llm-soc
OUT=$REPO/npu/syn/out/$TAG/fc
mkdir -p $OUT
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
FC=$(ls -d /tools/software/synopsys/fusioncompiler/*/bin/fc_shell 2>/dev/null | tail -1)
PT=$(ls -d /tools/software/synopsys/prime*/*/bin/pt_shell 2>/dev/null | tail -1)
[ -x "$FC" ] || { echo "fc_shell not found under /tools/software"; ls /tools/software; exit 1; }
cd $OUT
FC_TOP=$TOP FC_RTL="$RTL" FC_CLK_NS=$CLK FC_CLKPORT=$CLKP FC_OUT=$OUT $FC -f $REPO/npu/syn/fc/fc.tcl > fc.log 2>&1
SPEF=$(ls $OUT/$TOP*.spef* 2>/dev/null | head -1)
[ -x "$PT" ] && PT_TOP=$TOP PT_NETLIST=$OUT/$TOP.route.v PT_SPEF=$SPEF PT_CLK_NS=$CLK PT_CLKPORT=$CLKP PT_OUT=$OUT \
  $PT -f $REPO/npu/syn/fc/pt.tcl > pt.log 2>&1
grep -E "Critical Path Slack|Cell Area|Design Area" $OUT/qor.3.route.rpt | head
