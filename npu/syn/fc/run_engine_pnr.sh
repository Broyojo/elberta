#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Place and route one NPU engine with its memories as SRAM macros: emit the RTL (NPU_EMIT_SYN, memories black
# boxed), implement them with mem_macros.py, then Fusion Compiler + PrimeTime (run_fc.sh).
#   [FC_UTIL=0.6] run_engine_pnr.sh <gemm|vxu|copy> "<mt nt fmaLat vlanes>" <clk_ns> <tag>
set -e
ENG=$1; PARAMS=$2; CLK=$3; TAG=$4
REPO=$HOME/edge-llm-soc
OUT=$REPO/npu/syn/out/$TAG
mkdir -p $OUT/rtl
source $HOME/opt/miniforge3/etc/profile.d/conda.sh; cd $HOME/work/chipyard; source env.sh >/dev/null
cd $REPO/npu/rtl/unit
NPU_EMIT_SYN=1 flock $HOME/.npu_sbt.lock sbt -batch "runMain npu.Emit $ENG $OUT/rtl $PARAMS" > $OUT/sbt.log 2>&1
TOP=$(case $ENG in vxu) echo VxuEngine;; gemm) echo GemmEngine;; copy) echo CopyEngine;; esac)
python3 $REPO/npu/syn/fc/mem_macros.py $OUT/rtl/$TOP.sv $OUT/macros.v --list-cells > $OUT/macro_cells.txt 2> $OUT/macro_map.txt
bash $REPO/npu/syn/fc/mk_macro_ndm.sh $(cat $OUT/macro_cells.txt)
FC_MACROS="$(cat $OUT/macro_cells.txt)" bash $REPO/npu/syn/fc/run_fc.sh $TOP "$OUT/rtl/$TOP.sv $OUT/macros.v" $CLK clock $TAG
