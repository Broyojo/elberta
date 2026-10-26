#!/usr/bin/env python3
"""Self-checking testbenches for the SRAM-macro wrappers that npu/syn/fc/mem_macros.py generates (soc_macros.v): each
wrapper (a Chisel memory port interface over TSMC macros) is driven with random reads and masked writes and compared with
a behavioural memory of the same depth and width (read data one cycle after an enabled read, as a SyncReadMem port).
With --ref <top.mems.v>, every one-read/one-write wrapper is instead checked for equivalence with the Chipyard
behavioural module it replaces (renamed ref_*, written to <out>.ref.v): independent random reads and writes, often to
the same few words, so reads collide with same-cycle and later writes; the read outputs are compared on every cycle
in which the reference output is known.
   macro_tb_gen.py <soc_macros.v> <out.sv> [--ref <top.mems.v>]   -> one module per wrapper + a top that runs them all"""
import re, sys

src = open(sys.argv[1]).read()
REF = sys.argv[sys.argv.index("--ref") + 1] if "--ref" in sys.argv else None
if REF:  # the behavioural memories, renamed
    ref = open(REF).read()
    names = set(re.findall(r"module (\w+)", ref))
    ref = re.sub(r"\b(" + "|".join(sorted(names, key=len, reverse=True)) + r")\b", r"ref_\1", ref)
    open(sys.argv[2] + ".ref.v", "w").write(ref)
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
    elif REF:
        en_r = ", .R0_en(re)" if "R0_en" in p else ""
        conn = (f".R0_addr(ra), .R0_clk(clk){en_r}, .W0_addr(wa), .W0_clk(clk), .W0_data(wd), .W0_en(we)"
                + (", .W0_mask(m)" if nm else ""))
        o = [f"module {tb}(input clk, output reg [31:0] errs);",
             f"  reg [{A-1}:0] ra, wa, rq; reg re, we, rv; reg [{W-1}:0] wd; reg [{max(nm,1)-1}:0] m; wire [{W-1}:0] rd, rr;",
             f"  reg wr [0:{(1 << A) - 1}]; integer i;",
             f"  {name} u({conn}, .R0_data(rd));",
             f"  ref_{name} r({conn}, .R0_data(rr));",
             f"  initial #0.01 begin errs = 0; ra = 0; wa = 0; rq = 0; rv = 0; re = 0; we = 0; wd = 0; m = 0; for (i = 0; i < {1 << A}; i = i + 1) wr[i] = 0; end",
             # only words written since the start are compared (an unwritten macro word reads X, the reference random),
             # from the first read on (before it both read registers hold their random initial address)
             f"  always @(negedge clk) if (rv && wr[rq] && ^rr !== 1'bx && rd !== rr) begin errs <= errs + 1;",
             f"    if (errs < 4) $display(\"{name}: read %h expected %h at %t\", rd, rr, $time); end",
             "  always @(posedge clk) begin",
             # a masked word counts as written once a full-mask write lands (its other bits hold random initial values)
             "    if (re) begin rq <= ra; rv <= 1'b1; end if (we" + (" && &m" if nm else "") + ") wr[wa] <= 1'b1;",
             f"    ra <= #0.1 ($random & 1) ? ($random & 3) : $random; wa <= #0.1 ($random & 1) ? ($random & 3) : $random;",
             # idle for the first 40 ns: a cold dual-port model drops the first write's columns (random edge state);
             # in the SoC every memory is idle through reset for far longer
             f"    re <= #0.1 ($time > 40) & $random; we <= #0.1 ($time > 40) & $random; wd <= #0.1 {{{(W + 31) // 32}{{$random}}}}; m <= #0.1 $random;",
             "  end", "endmodule"]
        out += o
        continue
    else:
        rport = ".R0_addr(a), .R0_clk(clk), .R0_data(rd)" + (", .R0_en(en & ~wm)" if "R0_en" in p else "")
        o.append(f"  {name} u({rport}, .W0_addr(a), .W0_clk(clk), .W0_data(wd), .W0_en(en & wm)"
                 + (f", .W0_mask(m)" if nm else "") + ");")
    o += [f"  initial #0.01 begin errs = 0; chk = 0; a = 0; en = 0; wm = 0; wd = 0; m = 0; for (i = 0; i < {depth}; i = i + 1) begin mref[i] = 0; vref[i] = 0; end end",
          "  always @(posedge clk) begin",
          # only bits written since the start are checked (a never-written macro word reads X)
          f"    if (chk && ((rd ^ exp) & vexp) !== {W}'b0) begin errs <= errs + 1; if (errs < 4) $display(\"{name}: read %h expected %h (valid %h)\", rd, exp, vexp); end",
          "    chk <= 0;",
          "    if (en && !wm) begin exp <= mref[a]; vexp <= vref[a]; chk <= 1; end",
          "    if (en && wm) for (i = 0; i < %d; i = i + 1) if (%s) begin mref[a][i] <= wd[i]; vref[a][i] <= 1'b1; end" % (W, f"m[i/{gran}]" if nm else "1'b1"),
          # (the testbenches' own state is initialised at #0.01: +vcs+initreg+random overwrites what a time-0 initial sets)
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
