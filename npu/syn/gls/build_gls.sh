#!/bin/bash
[ -f "$HOME/.eda_site.sh" ] && . "$HOME/.eda_site.sh"   # site paths and license servers (see npu/syn/eda_site.example.sh)
# Gate-level VCS simulation: Chipyard harness (RTL) + the routed ChipTop netlist + TSMC cell / SRAM models (zero delay)
#   [CFG=<config>] build_gls.sh [tag] [netlist]   (default soc_linux_v5, its ChipTop.route.v) -> ~/work/gls/simv_gls_<tag>
# cells_init.v: the TSMC standard-cell Verilog library with flops initialised (eic only, PDK-derived).
# The SRAM models are mem_hold.sh copies (fault tables cleared, inputs delayed 50 ps); the dual-port macros' too (state initialised).
source ~/opt/miniforge3/etc/profile.d/conda.sh; cd ~/work/chipyard; source env.sh >/dev/null; source ~/work/vcsenv.sh
TAG=${1:-soc_linux_v5}
CFG=${CFG:-NpuLinuxConfig}  # the Chipyard config whose VCS harness wraps the netlist (an alias name for later P&R runs)
G=~/work/chipyard/sims/vcs/generated-src/chipyard.harness.TestHarness.$CFG
cd ~/work/gls
sort $G/chipyard.harness.TestHarness.$CFG.top.f | sed "s#^.*/##" | sort -u > top_names.txt
grep -v -F -f <(sed "s#^#/#" top_names.txt) $G/sim_files.common.f > harness.f
NET=${2:-~/edge-llm-soc/npu/syn/out/$TAG/fc/ChipTop.route.v}
CELL=$HOME/work/gls/cells_init.v
SV=${TN28HPCP:?set TN28HPCP to the TSMC 28HPC+ library root}/ORG/tsmc/SRAM/temn28hpcphssrammacros_170a/temn28hpcphssrammacros_110a_vlg/TSMCHOME/sram/Front_End/verilog/temn28hpcphssrammacros_110a
MH=~/work/gls/mems_hold
DP=${TN28HPCP:?set TN28HPCP to the TSMC 28HPC+ library root}/ORG/tsmc/SRAM/cleanup
bash ~/edge-llm-soc/npu/syn/gls/mem_hold.sh $MH $SV/tem5n28hpcplvta1024x36m4swso_110a/tem5n28hpcplvta1024x36m4swso_110a_tt0p9v25c.v \
  $SV/tem5n28hpcplvta128x64m4swso_110a/tem5n28hpcplvta128x64m4swso_110a_tt0p9v25c.v $SV/tem5n28hpcplvta64x64m4swso_110a/tem5n28hpcplvta64x64m4swso_110a_tt0p9v25c.v \
  ${TN28HPCP:?set TN28HPCP to the TSMC 28HPC+ library root}/CAT/Memory/TS1N28HPCPL2SVTB4096X64M4MWBASO_tt0p9v25c.v \
  $(for z in 256x32 512x32 512x64 512x128; do ls $DP/TN28_${z}_RVT_DP*/SRAM_dpMemCluster_${z}_tt0p9v25c.v; done)
MEMS="-v $MH/tem5n28hpcplvta1024x36m4swso_110a_tt0p9v25c.v -v $MH/tem5n28hpcplvta128x64m4swso_110a_tt0p9v25c.v -v $MH/tem5n28hpcplvta64x64m4swso_110a_tt0p9v25c.v -v $MH/TS1N28HPCPL2SVTB4096X64M4MWBASO_tt0p9v25c.v $(for z in 256x32 512x32 512x64 512x128; do echo -n "-v $MH/SRAM_dpMemCluster_${z}_tt0p9v25c.v "; done)"
CY=~/work/chipyard
nice vcs -full64 -CFLAGS "-O3 -std=c++17 -I$CY/.conda-env/riscv-tools/include -I$CY/tools/DRAMSim2 -I$G/gen-collateral" \
  -LDFLAGS "-L$CY/.conda-env/riscv-tools/lib -Wl,-rpath,$CY/.conda-env/riscv-tools/lib -L$CY/sims/vcs -L$CY/tools/DRAMSim2" -lriscv -lfesvr -ldramsim \
  -notice -line -timescale=1ns/10ps -quiet +rad +vcs+lic+wait -sverilog +systemverilogext+.sv+.svi+.svh+.svt +libext+.sv+.v +v2k \
  -f harness.f $NET -v $CELL $MEMS +nospecify +notimingcheck -debug_access+all -kdb -lca -top TestDriver \
  +incdir+$G/gen-collateral +vcs+initreg+random \
  +define+CLOCK_PERIOD=1.0 +define+RESET_DELAY=777.7 +define+PRINTF_COND=TestDriver.printf_cond +define+STOP_COND=!TestDriver.reset \
  +define+MODEL=TestHarness +define+RANDOMIZE_MEM_INIT +define+RANDOMIZE_REG_INIT +define+RANDOMIZE_GARBAGE_ASSIGN \
  +define+RANDOMIZE_INVALID_ASSIGN +define+SIMULATION +define+VCS +define+FSDB +define+DEBUG +define+TSMC_INITIALIZE_MEM +define+UNIT_DELAY +define+no_warning +define+TSMC_NO_TESTPINS_WARNING \
  -o simv_gls_$TAG -Mdir=csrc_gls_$TAG > build_$TAG.log 2>&1 && echo GLS_OK || echo GLS_FAILED
