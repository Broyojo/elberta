#!/usr/bin/env python3
"""Self-checking testbenches for the SRAM-macro wrappers that npu/syn/fc/mem_macros.py generates (soc_macros.v): each
wrapper (a Chisel memory port interface over TSMC macros) is driven with random reads and masked writes and compared with
a behavioural memory of the same depth and width (read data one cycle after an enabled read, as a SyncReadMem port).
   macro_tb_gen.py <soc_macros.v> <out.sv>      -> one module per wrapper + a top that runs them all"""
import re, sys

src = open(sys.argv[1]).read()
mods = re.findall(r"module (\w+)\((.*?)\);", src, re.S)
out = ["`timescale 1ns/1ps"]
tops = []
for name, ports in mods:
    p = {}
    for d, w, n in re.findall(r"(input|output)\s*(\[\d+:0\])?\s*(\w+)", ports):
        p[n] = int(re.match(r"\[(\d+)", w).group(1)) + 1 if w else 1
    rw = "RW0_addr" in p
    A = p["RW0_addr" if rw else "R0_addr"]
    W = p["RW0_rdata" if rw else "R0_data"]
    mk = "RW0_wmask" if rw else "W0_mask"
    nm = p.get(mk, 0)
    gran = W // nm if nm else W
    depth = 1 << A
    tb = f"tb_{name}"
    tops.append(tb)
    o = [f"module {tb}(input clk, output reg [31:0] errs);",
         f"  reg [{A-1}:0] a; reg en, wm; reg [{W-1}:0] wd; reg [{max(nm,1)-1}:0] m;",
         f"  wire [{W-1}:0] rd; reg [{W-1}:0] mref [0:{depth-1}]; reg [{W-1}:0] vref [0:{depth-1}]; reg [{W-1}:0] exp, vexp; reg chk; integer i;"]
    if rw:
        o.append(f"  {name} u(.RW0_addr(a), .RW0_clk(clk), .RW0_wdata(wd), .RW0_rdata(rd), .RW0_en(en), .RW0_wmode(wm)"
                 + (f", .RW0_wmask(m)" if nm else "") + ");")
    else:
        rport = ".R0_addr(a), .R0_clk(clk), .R0_data(rd)" + (", .R0_en(en & ~wm)" if "R0_en" in p else "")
        o.append(f"  {name} u({rport}, .W0_addr(a), .W0_clk(clk), .W0_data(wd), .W0_en(en & wm)"
                 + (f", .W0_mask(m)" if nm else "") + ");")
    o += [f"  initial begin errs = 0; chk = 0; a = 0; en = 0; wm = 0; wd = 0; m = 0; for (i = 0; i < {depth}; i = i + 1) begin mref[i] = 0; vref[i] = 0; end end",
          "  always @(posedge clk) begin",
          # only bits written since the start are checked (a never-written macro word reads X)
          f"    if (chk && ((rd ^ exp) & vexp) !== {W}'b0) begin errs <= errs + 1; if (errs < 4) $display(\"{name}: read %h expected %h (valid %h)\", rd, exp, vexp); end",
          "    chk <= 0;",
          "    if (en && !wm) begin exp <= mref[a]; vexp <= vref[a]; chk <= 1; end",
          "    if (en && wm) for (i = 0; i < %d; i = i + 1) if (%s) begin mref[a][i] <= wd[i]; vref[a][i] <= 1'b1; end" % (W, f"m[i/{gran}]" if nm else "1'b1"),
          # inputs change 100 ps after the edge (clock-to-Q), so a gated macro clock a delta later sees settled inputs
          f"    a <= #0.1 $random; en <= #0.1 ($random & 3) != 0; wm <= #0.1 ($random & 1); wd <= #0.1 {{{(W + 31) // 32}{{$random}}}}; m <= #0.1 $random;",
          "  end",
          "endmodule"]
    out += o
out += ["module tb_macros;", "  reg clk = 0; always #1 clk = ~clk;"]
for t in tops:
    out.append(f"  wire [31:0] e_{t}; {t} i_{t}(.clk(clk), .errs(e_{t}));")
out += ["  initial begin", "    #40000;"]
for t in tops:
    out.append(f"    $display(\"%-60s errors %0d\", \"{t[3:]}\", e_{t});")
out += ["    $finish;", "  end", "endmodule"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print(f"{len(tops)} wrappers")
