#!/usr/bin/env python3
"""Give firtool's behavioural memories the read-port behaviour of the memories the SoC is built with: the read
address is captured only on an enabled read and the output holds the word read (SRAM macro Q, FPGA block RAM,
Chipyard's MacroCompiler models in *.top.mems.v).  firtool's own model returns X after a cycle without a read; the
GEMM engine reads a buffer word once and uses it for several steps (Gemm.scala, "stage 0").
   hold_mem.py <engine.sv>     (in place)"""
import re, sys

p = sys.argv[1]
s = open(p).read()
s, n1 = re.subn(r"(\n\s*)(_R(\d+)_addr_d0 <= R\3_addr;)", r"\1if (R\3_en) \2", s)
s, n2 = re.subn(r"assign R(\d+)_data = _R\1_en_d0 \? (Memory\[_R\1_addr_d0\]) : \d+'bx;", r"assign R\1_data = \2;", s)
open(p, "w").write(s)
print(f"hold_mem: {n1} read ports latch on enable, {n2} outputs hold")
