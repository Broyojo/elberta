#!/bin/bash
# Equivalence testbenches of every SRAM wrapper mem_macros.py generates (MEM_FLOP_DEPTH=8, MEM_CLOCK_GATE=1, as the
# SoC P&R) against the Chipyard behavioural memories (macro_tb_gen.py --ref), on the TSMC SRAM / cell models (eic).
#   mtb_ref.sh [config]       -> ~/work/gls/mtb_ref/run.log
source ~/work/vcsenv.sh
CFG=${1:-NpuLinuxConfig}
G=~/work/chipyard/sims/vcs/generated-src/chipyard.harness.TestHarness.$CFG/gen-collateral/chipyard.harness.TestHarness.$CFG.top.mems.v
R=~/edge-llm-soc/npu
D=${MTB_DIR:-~/work/gls/mtb_ref}; mkdir -p $D && cd $D
cp ../mtb/*_initial.cde . 2>/dev/null
MEM_FLOP_DEPTH=8 MEM_CLOCK_GATE=1 python3 ${MEM_MACROS_PY:-$R/syn/fc/mem_macros.py} $G soc_macros.v 2> gen.log
cat gen.log
python3 $R/syn/power/macro_tb_gen.py soc_macros.v tb.sv --ref $G
MH=~/work/gls/mems_hold
DP=/path/to/TN28HPCP/ORG/tsmc/SRAM/cleanup
MEMS="$(for f in $MH/*.v; do echo -n "-v $f "; done) $(for s in 256x32 512x32 512x64 512x128; do echo -n "-v $(ls $DP/TN28_${s}_RVT_DP*/SRAM_dpMemCluster_${s}_tt0p9v25c.v) "; done)"
vcs -full64 -sverilog -timescale=1ns/1ps -quiet +vcs+lic+wait tb.sv tb.sv.ref.v soc_macros.v -v ~/work/gls/cells_init.v $MEMS +nospecify +notimingcheck \
  -top tb_macros +vcs+initreg+random +define+TSMC_INITIALIZE_MEM +define+UNIT_DELAY +define+no_warning +define+TSMC_NO_TESTPINS_WARNING -o tbm > vcs.log 2>&1 \
  || { echo VCS FAILED; grep -i -A3 error vcs.log | head -20; exit 1; }
./tbm +vcs+initreg+0 > run.log 2>&1; echo "$(grep -c 'errors 0' run.log) wrappers with 0 errors"; grep "errors" run.log | grep -v "errors 0"; grep -m8 "expected" run.log
