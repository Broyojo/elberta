#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Copy a routed FC run and clean up its remaining route DRCs (drc_fix.tcl), then re-run PrimeTime.
#   run_drc_fix.sh <top> <clk_ns> <clock port> <from tag> <new tag>     e.g. ChipTop 1.0 clock_uncore soc_linux_v3 soc_linux_v3_drc
set -e
TOP=$1; CLK=$2; CLKP=$3; FROM=$4; TAG=$5
REPO=$HOME/edge-llm-soc
SRC=$REPO/npu/syn/out/$FROM/fc
OUT=$REPO/npu/syn/out/$TAG/fc
mkdir -p $OUT
cp -a $SRC/$TOP.dlib $OUT/
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
export LD_PRELOAD="/lib64/libcrypto.so.1.1 /lib64/libk5crypto.so.3"
FC=/tools/software/synopsys/fusioncompiler/latest/bin/fc_shell
cd $OUT
FC_TOP=$TOP FC_OUT=$OUT $FC -f $REPO/npu/syn/fc/drc_fix.tcl > fc.log 2>&1
grep -E "Total number of DRCs|TOTAL VIOLATIONS" fc.log | tail -2
bash $REPO/npu/syn/fc/run_pt.sh $TOP $CLK $CLKP $TAG
