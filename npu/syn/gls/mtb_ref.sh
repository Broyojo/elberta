#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Equivalence testbenches of every SRAM wrapper mem_macros.py generates (MEM_FLOP_DEPTH=8, MEM_CLOCK_GATE=1, as the
# SoC P&R) against the Chipyard behavioural memories (macro_tb_gen.py --ref), on the TSMC SRAM / cell models (eic).
#   mtb_ref.sh [config]       -> ~/work/gls/mtb_ref/run_{0,random}.log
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
MEMS="$(for f in $MH/*.v; do echo -n "-v $f "; done)"   # build_gls.sh writes these copies, the dual-port ones included
vcs -full64 -sverilog -timescale=1ns/1ps -quiet +vcs+lic+wait tb.sv tb.sv.ref.v soc_macros.v -v ~/work/gls/cells_init.v $MEMS +nospecify +notimingcheck \
  -top tb_macros +vcs+initreg+random +define+TSMC_INITIALIZE_MEM +define+UNIT_DELAY +define+no_warning +define+TSMC_NO_TESTPINS_WARNING -o tbm > vcs.log 2>&1 \
  || { echo VCS FAILED; grep -i -A3 error vcs.log | head -20; exit 1; }
# registers zeroed, then randomised (as in the gate-level simulation: random model state found the dual-port models' trap)
for init in 0 random; do
  ./tbm +vcs+initreg+$init > run_$init.log 2>&1; echo "initreg $init: $(grep -c 'errors 0' run_$init.log) wrappers with 0 errors"
  grep "errors" run_$init.log | grep -v "errors 0"; grep -m8 "expected" run_$init.log
done
