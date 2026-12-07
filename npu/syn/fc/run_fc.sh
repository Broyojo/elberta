#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Place and route one block with Fusion Compiler, then sign off timing/power in PrimeTime.
#   [FC_MACROS="<macro> ..."] [FC_UTIL=0.6] run_fc.sh <top> "<rtl files>" <clk_ns> <clock port> <tag>
#   [FC_FROM=s1_compile|s2_clock [FC_SKIP_FINAL_OPTO=1]] resumes a run from an fc.tcl checkpoint (fc_resume.tcl)
# Needs membership in the lab's EDA tools group (/tools/software).  Outputs in npu/syn/out/<tag>/fc.
set -e
TOP=$1; RTL=$2; CLK=$3; CLKP=$4; TAG=$5
REPO=$HOME/edge-llm-soc
OUT=$REPO/npu/syn/out/$TAG/fc
mkdir -p $OUT
export SNPSLMD_LICENSE_FILE="${SNPSLMD_LICENSE_FILE:?set SNPSLMD_LICENSE_FILE to your Synopsys license server}"
export LM_LICENSE_FILE=$SNPSLMD_LICENSE_FILE
# The 2023.12 tools bundle an older libk5crypto/libcrypto (RPATH) that no longer matches the
# system libkrb5 after an OS update; force the system pair.
export LD_PRELOAD="/lib64/libcrypto.so.1.1 /lib64/libk5crypto.so.3"
FC=/tools/software/synopsys/fusioncompiler/latest/bin/fc_shell
PT=/tools/software/synopsys/prime/latest/bin/pt_shell
[ -x "$FC" ] || { echo "fc_shell not found under /tools/software"; ls /tools/software; exit 1; }
cd $OUT
# firtool appends metadata (seq_mems.json, ...) after a '----- 8< -----' marker; give FC clean copies
CLEAN=""
for f in $RTL; do
  if grep -q -- '----- 8< -----' $f; then sed '/----- 8< -----/,$d' $f > $OUT/$(basename $f); f=$OUT/$(basename $f); fi
  CLEAN="$CLEAN $f"
done
RTL=$CLEAN
[ -n "$FC_MACROS" ] && export FC_MACRO_NDMS="$(for m in $FC_MACROS; do echo -n "$HOME/work/sram_mc/lib/$m.ndm "; done)"
# FC_FROM=<checkpoint>: continue a previous run from $OUT/$TOP.dlib:<checkpoint> (fc_resume.tcl) instead of starting over
if [ -n "$FC_FROM" ]; then
  FC_TOP=$TOP FC_OUT=$OUT FC_DIR=$REPO/npu/syn/fc $FC -f $REPO/npu/syn/fc/fc_resume.tcl > fc_resume_$FC_FROM.log 2>&1
else
  FC_TOP=$TOP FC_RTL="$RTL" FC_CLK_NS=$CLK FC_CLKPORT=$CLKP FC_OUT=$OUT FC_DIR=$REPO/npu/syn/fc $FC -f $REPO/npu/syn/fc/fc.tcl > fc.log 2>&1
fi
SPEF=$(ls $OUT/$TOP*.spef* 2>/dev/null | head -1)
[ -x "$PT" ] && PT_EXTRA_DB="$(for m in $FC_MACROS; do echo -n "$HOME/work/sram_mc/lib/${m}_tt0p9v25c.db "; done)" PT_TOP=$TOP PT_NETLIST=$OUT/$TOP.route.v PT_SPEF=$SPEF PT_CLK_NS=$CLK PT_CLKPORT=$CLKP PT_OUT=$OUT \
  $PT -f $REPO/npu/syn/fc/pt.tcl > pt.log 2>&1
grep -E "Critical Path Slack|Cell Area|Design Area" $OUT/qor.3.route.rpt | head
