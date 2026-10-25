#!/bin/bash
# Copies of the TSMC SRAM Verilog models for the gate-level simulation (build_gls.sh).
# 1. The models' stuck-at fault tables (stuckAt0Addr / stuckAt1Addr / ...Bit; an X entry is an empty slot) are reset to
#    X 10 ps into the simulation (after VCS applies +vcs+initreg; an initial block at time 0 runs before it).  VCS +vcs+initreg+random fills them with random addresses and bit masks, so random bits of random
#    words stick at 0 / 1 on every write: the gate-level boot fetched 0x20551073 for the boot ROM's 0x30551073 because
#    the icache data macro stored 0x20451040 for it.
# 2. A 50 ps delay on every data / address / control input buffer (not CLK): every macro samples its pre-edge inputs
#    whatever the delta-cycle order of a zero-delay netlist's clock tree (the cell models' clock-to-Q delay already
#    covers it in this netlist; this keeps it true for any netlist).
#   mem_hold.sh <out dir> <model.v> ...      writes <out dir>/<basename>
set -e
OUT=$1; shift
mkdir -p $OUT
for f in "$@"; do
  sed -E -e '/^reg \[numBit-1:0\] stuckAt1Bit \[numStuckAt:0\];/a\
integer saClr; initial #0.01 for (saClr = 0; saClr <= numStuckAt; saClr = saClr + 1) begin stuckAt0Addr[saClr] = {numWordAddr{1'"'"'bx}}; stuckAt1Addr[saClr] = {numWordAddr{1'"'"'bx}}; stuckAt0Bit[saClr] = {numBit{1'"'"'bx}}; stuckAt1Bit[saClr] = {numBit{1'"'"'bx}}; end
' -e 's/^( *)buf( +(s(A|BWEB|D)[0-9]+ +)?\((A|AM|BWEB|BWEBM|D|DM|CEB|CEBM|WEB|WEBM)(_i\[[0-9]+\]|_i) *,)/\1buf #0.05\2/' $f > $OUT/$(basename $f)
  echo "$(basename $f): $(grep -c 'buf #0.05' $OUT/$(basename $f)) delayed input buffers, $(grep -c 'initial #0.01 for (saClr' $OUT/$(basename $f)) fault-table reset"
done
