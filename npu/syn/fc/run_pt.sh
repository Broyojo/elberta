#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Re-run only the PrimeTime sign-off of a routed FC block (after editing pt.tcl).
#   run_pt.sh <top> <clk_ns> <clock port> <tag>     (links every SRAM macro library in ~/work/sram_mc/lib)
#   PT_FOCUS="*/wdQ*/D ..." PT_FOCUS_ONLY=1 run_pt.sh ...   only the worst paths into those pins (pt_focus.rpt)
set -e
TOP=$1; CLK=$2; CLKP=$3; TAG=$4
REPO=$HOME/edge-llm-soc
OUT=$REPO/npu/syn/out/$TAG/fc
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
export LD_PRELOAD="/lib64/libcrypto.so.1.1 /lib64/libk5crypto.so.3"
PT=/tools/software/synopsys/prime/latest/bin/pt_shell
cd $OUT
SPEF=$(ls $OUT/$TOP*.spef* 2>/dev/null | head -1)
PT_EXTRA_DB="$(ls $HOME/work/sram_mc/lib/*_tt0p9v25c.db | tr "\n" " ")" PT_TOP=$TOP PT_NETLIST=$OUT/$TOP.route.v \
  PT_SPEF=$SPEF PT_CLK_NS=$CLK PT_CLKPORT=$CLKP PT_OUT=$OUT $PT -f $REPO/npu/syn/fc/pt.tcl > pt.log 2>&1
grep -E "slack" $OUT/pt_timing_r2r.rpt | head -5
