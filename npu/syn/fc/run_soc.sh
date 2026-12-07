#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Place and route the whole SoC (Chipyard ChipTop: Rocket tile(s), L2, NPU, DMA, peripherals) with Fusion
# Compiler on TSMC 28HPC+.  Memories become SRAM macros (mem_macros.py), the clock gate a TSMC ICG.
#   run_soc.sh <Config> <clk_ns> <tag>     e.g. run_soc.sh NpuLinuxConfig 1.0 soc_linux
set -e
CFG=$1; CLK=$2; TAG=$3
REPO=$HOME/edge-llm-soc
G=$HOME/work/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$CFG
OUT=$REPO/npu/syn/out/$TAG
mkdir -p $OUT
python3 $REPO/npu/syn/fc/mem_macros.py $G/gen-collateral/chipyard.harness.TestHarness.$CFG.top.mems.v $OUT/soc_macros.v --list-cells \
  > $OUT/macro_cells.txt 2> $OUT/macro_map.txt
bash $REPO/npu/syn/fc/mk_macro_ndm.sh $(cat $OUT/macro_cells.txt)
RTL=$(grep -vE "EICG_wrapper|mems\.v|plusarg_reader" $G/chipyard.harness.TestHarness.$CFG.top.f | tr '\n' ' ')
RTL="$RTL $REPO/npu/syn/fc/EICG_wrapper_tsmc28.v $REPO/npu/syn/fc/plusarg_reader_syn.v $OUT/soc_macros.v"
FC_UTIL=${FC_UTIL:-0.5} FC_SDC=$REPO/npu/syn/fc/soc.sdc FC_MACROS="$(cat $OUT/macro_cells.txt)" \
  bash $REPO/npu/syn/fc/run_fc.sh ChipTop "$RTL" $CLK clock_uncore $TAG
