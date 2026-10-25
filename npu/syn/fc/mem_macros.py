#!/usr/bin/env python3
"""Implement black-boxed memories for place and route with TSMC 28HPC+ single-port SRAM macros.

Input is either an engine emitted with NPU_EMIT_SYN=1 (`// external module <name>_ext`, port widths taken
from the Chisel wrapper that instantiates it) or a Chipyard `*.top.mems.v` (behavioural `<name>_ext`
modules).  Port styles: one-read/one-write (R0_*, W0_*[, W0_mask]) and single read-write (RW0_*, RW0_wmode
[, RW0_wmask]).  Each memory becomes the smallest-area tiling of one macro type (columns across the width,
banks across the depth, bit-write masks expanded from the mask granularity); memories of at most FLOP_BITS
bits or FLOP_DEPTH words become flops.

A one-read/one-write memory on a single-port macro serves the write when both arrive in the same cycle
(write priority): a physical stand-in for a two-port array of the same shape.  A two-port register file of
these shapes is larger per bit, so the memory area is if anything optimistic.

    mem_macros.py <engine.sv | top.mems.v> <out.v> [--list-cells]
"""
import math
import os
import re
import sys

# cell, words, bits, address bits, macro area (um^2, from the LEF SIZE), extra input pins tied low
MACROS = [
    ("TEM5N28HPCPLVTA64X64M4SWSO", 64, 64, 6, None, ()),
    ("TEM5N28HPCPLVTA128X64M4SWSO", 128, 64, 7, None, ()),
    ("TEM5N28HPCPLVTA256X64M4SWSO", 256, 64, 8, None, ()),
    ("TEM5N28HPCPLVTA1024X36M4SWSO", 1024, 36, 10, None, ()),
    ("TS1N28HPCPL2SVTB4096X64M4MWBASO", 4096, 64, 12, None,
     ("BIST", "AWT", "CEBM", "WEBM", "AM[11:0]", "DM[63:0]", "BWEBM[63:0]")),
]
LIBNAME = {"TEM5N28HPCPLVTA64X64M4SWSO": "tem5n28hpcplvta64x64m4swso_110a",
           "TEM5N28HPCPLVTA128X64M4SWSO": "tem5n28hpcplvta128x64m4swso_110a",
           "TEM5N28HPCPLVTA256X64M4SWSO": "tem5n28hpcplvta256x64m4swso_110a",
           "TEM5N28HPCPLVTA1024X36M4SWSO": "tem5n28hpcplvta1024x36m4swso_110a",
           "TS1N28HPCPL2SVTB4096X64M4MWBASO": "TS1N28HPCPL2SVTB4096X64M4MWBASO"}
FLOP_DEPTH = int(os.environ.get("MEM_FLOP_DEPTH", 16))  # e.g. 8: 16-deep wide buffers become macros
FLOP_BITS = int(os.environ.get("MEM_FLOP_BITS", 2048))
CLOCK_GATE = os.environ.get("MEM_CLOCK_GATE", "0") == "1"
ICG = os.environ.get("MEM_ICG_CELL", "CKLNQD4BWP30P140")  # TSMC 28HPC+ latch-based integrated clock gate


def tie(p):
    m = re.match(r"(\w+)\[(\d+):0\]", p)
    return (m.group(1), int(m.group(2)) + 1) if m else (p, 1)


def ports_of(decl):
    """port list text -> {name: width}; handles 'input [7:0] a, b,' continuation names"""
    w, width = {}, 1
    for item in decl.split(","):
        m = re.match(r"\s*(?:(input|output)\s*(?:logic|wire)?\s*(?:\[(\d+):0\])?)?\s*(\w+)\s*$", item)
        if not m:
            continue
        if m.group(1):
            width = int(m.group(2)) + 1 if m.group(2) else 1
        w[m.group(3)] = width
    return w


def parse(src):
    """-> list of (name, ports{name: width})"""
    mems = []
    exts = re.findall(r"// external module (\w+)", src)
    if exts:
        for ext in sorted(set(exts)):
            m = re.search(r"module (\w+)\(([^;]*?)\);\s*\n\s*" + ext + r" ", src, re.S)
            w = ports_of(m.group(2))
            # ports the wrapper ties off (e.g. .R0_en (1'h1)) are not in its port list: take the names from the
            # instance connections (tied-off ports are 1-bit enables)
            inst = re.search(r"\b" + ext + r"\s+\w+\s*\((.*?)\);", src[m.start():], re.S)
            for pn in re.findall(r"\.(\w+)\s*\(", inst.group(1)) if inst else []:
                w.setdefault(pn, 1)
            mems.append((ext, w))
    else:
        for m in re.finditer(r"module (\w+_ext)\((.*?)\);", src, re.S):
            mems.append((m.group(1), ports_of(m.group(2))))
    return mems


def gen(name, w):
    rw = "RW0_addr" in w
    P = "RW0_" if rw else ""
    abits = w["RW0_addr"] if rw else w["R0_addr"]
    width = w["RW0_rdata"] if rw else w["R0_data"]
    mk = "RW0_wmask" if rw else "W0_mask"
    nmask = w.get(mk, 0)
    gran = width // nmask if nmask else width
    depth = 1 << abits
    hdr_ports = [f"input [{abits-1}:0] {k}" if k.endswith("addr") else
                 (f"output [{width-1}:0] {k}" if k in ("RW0_rdata", "R0_data") else
                  (f"input [{v-1}:0] {k}" if v > 1 else f"input {k}")) for k, v in w.items()]
    hdr = f"module {name}(\n  " + ",\n  ".join(hdr_ports) + ");\n"
    # common signals: clk, enable, write enable, address, write data, per-bit write enable, read data
    if rw:
        body = (f"  wire clk = RW0_clk;\n  wire en = RW0_en;\n  wire we = RW0_en & RW0_wmode;\n"
                f"  wire [{abits-1}:0] addr = RW0_addr;\n  wire [{width-1}:0] wd = RW0_wdata;\n")
        rd = "RW0_rdata"
    else:
        ren = "R0_en" if "R0_en" in w else "1'b1"  # read port without an enable: read every cycle
        body = (f"  wire clk = R0_clk;\n  wire en = {ren} | W0_en;\n  wire we = W0_en;\n"
                f"  wire [{abits-1}:0] addr = W0_en ? W0_addr : R0_addr;\n  wire [{width-1}:0] wd = W0_data;\n")
        rd = "R0_data"
    mbit = lambda i: mk if nmask == 1 else f"{mk}[{i}]"
    bm = ("{" + ",".join(f"{{{gran}{{{mbit(i)}}}}}" for i in reversed(range(nmask))) + "}"
          if nmask else f"{{{width}{{1'b1}}}}")
    body += f"  wire [{width-1}:0] bm = {bm};\n"
    if depth <= FLOP_DEPTH or depth * width <= FLOP_BITS:
        body += (f"  reg [{width-1}:0] ram [0:{depth-1}];\n  reg [{width-1}:0] q;\n"
                 f"  always @(posedge clk) begin\n"
                 f"    if (we) ram[addr] <= (ram[addr] & ~bm) | (wd & bm);\n"
                 f"    if (en & ~we) q <= ram[addr];\n  end\n  assign {rd} = q;\n")
        return hdr + body + "endmodule\n", f"flops {depth}x{width}", None, 0, 0.0
    best = None
    for cell, md, mw, mab, marea, ties in MACROS:
        banks, cols = math.ceil(depth / md), math.ceil(width / mw)
        area = banks * cols * marea
        if best is None or area < best[0]:
            best = (area, cell, md, mw, mab, ties, banks, cols)
    area, cell, md, mw, mab, ties, banks, cols = best
    W = cols * mw
    lo = min(abits, mab)
    body += (f"  wire [{W-1}:0] wdp = {{{W - width}'b0, wd}};\n" if W > width else f"  wire [{W-1}:0] wdp = wd;\n")
    body += (f"  wire [{W-1}:0] bweb = ~{{{W - width}'b0, bm}};\n" if W > width else f"  wire [{W-1}:0] bweb = ~bm;\n")
    a = f"{{{mab - lo}'b0, addr[{lo-1}:0]}}" if mab > lo else f"addr[{lo-1}:0]"
    tie_s = "".join(f", .{tie(t)[0]}({tie(t)[1]}'b0)" for t in ties)
    body += f"  wire [{W-1}:0] q [0:{banks-1}];\n"
    if banks > 1:
        hb = abits - lo
        body += f"  wire [{hb-1}:0] bank = addr[{abits-1}:{lo}];\n  reg [{hb-1}:0] bank_q;\n  always @(posedge clk) if (en) bank_q <= bank;\n"
        body += f"  assign {rd} = q[bank_q][{width-1}:0];\n"
    else:
        body += f"  assign {rd} = q[0][{width-1}:0];\n"
    sel = "en" if banks == 1 else "(en & (bank == b))"
    # MEM_CLOCK_GATE=1: each bank's clock goes through an integrated clock gate enabled with the bank's access, so a
    # macro that is not accessed sees no clock edge (PrimeTime: a disabled 28 nm macro still draws 0.37 mW at 1 GHz
    # from its clock pin)
    body += "  genvar b, c;\n  generate for (b = 0; b < %d; b = b + 1) begin : bk\n" % banks
    if CLOCK_GATE:
        body += f"    wire gclk;\n    {ICG} cg (.CP(clk), .E({sel}), .TE(1'b0), .Q(gclk));\n"
    body += "    for (c = 0; c < %d; c = c + 1) begin : col\n" % cols
    mclk = "gclk" if CLOCK_GATE else "clk"
    body += (f"      {cell} m (.CLK({mclk}), .CEB(~{sel}), .WEB(~we), .A({a}), .D(wdp[c*{mw} +: {mw}]),\n"
             f"        .BWEB(bweb[c*{mw} +: {mw}]), .Q(q[b][c*{mw} +: {mw}]), .SD(1'b0), .SLP(1'b0){tie_s});\n")
    body += "    end\n  end endgenerate\n"
    return hdr + body + "endmodule\n", f"{banks}x{cols} {cell} ({depth}x{width})", cell, banks * cols, area


if __name__ == "__main__":
    src = open(sys.argv[1]).read()
    out, cells = [], set()
    tot_area = 0.0
    for name, w in parse(src):
        v, kind, cell, n, area = gen(name, w)
        inst = len(re.findall(r"^\s*" + name + r" \w+ \(", src, re.M)) or 1
        out.append(v)
        if cell:
            cells.add(LIBNAME[cell])
        tot_area += area * inst
        print(f"{name}: {inst} x {kind}" + (f", {n} macros, {area:.0f} um2 each" if cell else ""), file=sys.stderr)
    open(sys.argv[2], "w").write("// generated by npu/syn/fc/mem_macros.py\n" + "\n".join(out))
    print(f"macro area per instance set: {tot_area:.0f} um2", file=sys.stderr)
    if "--list-cells" in sys.argv:
        print(" ".join(sorted(cells)))
