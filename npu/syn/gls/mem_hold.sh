#!/bin/bash
# Copies of the TSMC SRAM Verilog models for zero-delay gate-level simulation, with a 50 ps delay on every data /
# address / control input buffer (not CLK).  In a zero-delay netlist the flops that drive a macro update in the same
# timestep as the macro's clock edge; when the macro's clock arrives through more buffers (delta cycles) than the
# flop clock + logic, the model latches some D / BWEB bits after they have changed (the gate-level boot fetched
# 0x20551073 for 0x30551073 from a half-old, half-new icache refill write).  The delay makes every macro sample
# its pre-edge inputs, as the silicon does (hold time).
#   mem_hold.sh <out dir> <model.v> ...      writes <out dir>/<basename>
set -e
OUT=$1; shift
mkdir -p $OUT
for f in "$@"; do
  sed -E 's/^( *)buf( +(s(A|BWEB|D)[0-9]+ +)?\((A|AM|BWEB|BWEBM|D|DM|CEB|CEBM|WEB|WEBM)(_i\[[0-9]+\]|_i) *,)/\1buf #0.05\2/' $f > $OUT/$(basename $f)
  echo "$(basename $f): $(grep -c 'buf #0.05' $OUT/$(basename $f)) delayed input buffers"
done
