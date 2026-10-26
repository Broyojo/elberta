#!/bin/bash
# Copies of the TSMC SRAM Verilog models for the gate-level simulation (build_gls.sh).
# 1. Model state that VCS +vcs+initreg+random randomises (it is applied after the time-0 initial blocks) is set again
#    10 ps into the simulation:
#    - the stuck-at fault tables (stuckAt0Addr / stuckAt1Addr / ...Bit; an X entry is an empty slot): random entries make
#      random bits of random words stick at 0 / 1 on every write (the gate-level boot fetched 0x20551073 for the boot
#      ROM's 0x30551073 because the icache data macro stored 0x20451040 for it);
#    - the previous-clock register a rising edge is detected against (clk_latch; RCLKA/B in the dual-port models): it
#      changes only on a clock event, so a gated macro clock held low since time 0 loses its first edge if it reads 1;
#    - the dual-port (SRAM_dpMemCluster_*) models' state initial block: they read or write only while the integer
#      clk_count is 0, so with it random they never do; and their mem_fault words, XORed into every read, are cleared.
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
' -e '/^reg clk_latch;$/a\
initial #0.01 clk_latch = 1'"'"'b0;
' -e '/^ *reg \[Ndata-1:0\] mem_fault \[Nword-1:0\];/a\
integer mfClr; initial #0.01 for (mfClr = 0; mfClr < Nword; mfClr = mfClr + 1) mem_fault[mfClr] = {Ndata{1'"'"'b0}};
' -e '/^initial begin$/{N;s/^initial begin\n( *assign EN = 1;)/initial #0.01 begin\n    RCLKA = 1'"'"'b0; RCLKB = 1'"'"'b0;\n\1/}' -e 's/^( *)buf( +(s(A|BWEB|D)[0-9]+ +)?\((A|AM|BWEB|BWEBM|D|DM|CEB|CEBM|WEB|WEBM)(_i\[[0-9]+\]|_i) *,)/\1buf #0.05\2/' $f > $OUT/$(basename $f)
  echo "$(basename $f): $(grep -c 'buf #0.05' $OUT/$(basename $f)) delayed input buffers, $(grep -c -E 'initial #0.01 for \((saClr|mfClr)' $OUT/$(basename $f)) fault-table reset, $(grep -c '^initial #0.01 begin' $OUT/$(basename $f)) state init, $(grep -c 'initial #0.01 clk_latch' $OUT/$(basename $f)) clk_latch init"
done
