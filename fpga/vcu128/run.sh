#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Build the VCU128 bitstream on eic (Vivado 2022.1).
#   fpga/vcu128/run.sh <tag> <CONFIG | NONE> [soc MHz] [bd|synth|impl] [ddr|hbm] [mem port bits: 64|512]     -> ~/edge-llm-soc/fpga/out/<tag>/top.bit
# CONFIG: a Chipyard config whose Verilog exists (scripts/npu_build CONFIG verilog); NONE = shell-only build.
set -e
TAG=$1; CONFIG=$2; MHZ=${3:-50}; STOP=${4:-impl}; MEM=${5:-ddr}; MW=${6:-64}
REPO=$HOME/edge-llm-soc
OUT=${FPGA_OUT:-$REPO/fpga/out}/$TAG
rm -rf $OUT; mkdir -p $OUT/src
# the build uses its own copy of the scripts / top level / constraints (later syncs do not affect a running build)
cp $(dirname $(readlink -f $0))/*.{tcl,v,xdc,sh} $OUT/src/
RTL=NONE
if [ "$CONFIG" != NONE ]; then
  G=$HOME/work/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$CONFIG
  RTL=$OUT/rtl; mkdir -p $RTL
  # ChipTop sources plus the blackbox models it instantiates (no simulation-only harness files)
  for f in $(cat $G/*.top.f) $G/gen-collateral/*.top.mems.v $G/gen-collateral/{EICG_wrapper,GenericDigitalInIOCell,GenericDigitalOutIOCell,plusarg_reader}.v; do
    cp $f $RTL/; basename $f; done | sort -u > $RTL/files.f
  cp $G/*.dts $OUT/
fi
source ${XILINX_ROOT:?set XILINX_ROOT to the Xilinx install root}/Vivado/2022.1/settings64.sh
export XILINXD_LICENSE_FILE=$HOME/.Xilinx/Xilinx.lic
cd $OUT
vivado -mode batch -nojournal -log vivado.log -source $OUT/src/build.tcl -tclargs $OUT $RTL $MHZ $STOP $MEM $MW > /dev/null 2>&1 || true
grep -E "^(ERROR|CRITICAL WARNING)|_STATUS|BD_OK|^BIT:|^ADDR" vivado.log | sort | uniq -c | sort -rn | head -40
