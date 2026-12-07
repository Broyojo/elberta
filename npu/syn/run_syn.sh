#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Synthesize an NPU engine with DC on eic.  run_syn.sh <engine> "<mt nt fmaLat vlanes>" <clk_ns> <tag>
set -e
ENG=$1; PARAMS=$2; CLK=$3; TAG=$4
REPO=$HOME/edge-llm-soc
OUT=$REPO/npu/syn/out/$TAG
mkdir -p $OUT
source $HOME/opt/miniforge3/etc/profile.d/conda.sh; cd $HOME/work/chipyard; source env.sh >/dev/null
cd $REPO/npu/rtl/unit
NPU_EMIT_SYN=1 flock $HOME/.npu_sbt.lock sbt -batch "runMain npu.Emit $ENG $OUT/rtl $PARAMS" > $OUT/sbt.log 2>&1
TOP=$(case $ENG in vxu) echo VxuEngine;; gemm) echo GemmEngine;; copy) echo CopyEngine;; esac)
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
DC=${SNPS_TOOLS:?set SNPS_TOOLS to the Synopsys tools root}/syn/T-2022.03-SP3/bin/dc_shell
cd $OUT
env ${SYN_TECH:+SYN_TECH=$SYN_TECH} ${SYN_VT:+SYN_VT=$SYN_VT} ${SYN_VOLT:+SYN_VOLT=$SYN_VOLT} ${SYN_QUICK:+SYN_QUICK=1} ${SYN_FAST:+SYN_FAST=1} ${SYN_GATE_CLOCK:+SYN_GATE_CLOCK=1} ${SYN_SAIFS:+SYN_SAIFS="$SYN_SAIFS"} SYN_TOP=$TOP SYN_RTL="$(ls $OUT/rtl/*.sv | tr '\n' ' ')" SYN_CLK_NS=$CLK SYN_OUT=$OUT/dc \
  $DC -f $REPO/npu/syn/dc.tcl > $OUT/dc.log 2>&1
grep -A30 "Area" $OUT/dc/qor.rpt | head -40
