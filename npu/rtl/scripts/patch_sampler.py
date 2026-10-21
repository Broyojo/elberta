"""Add a PC + NPU-state sampler to a Chipyard simulation's TestDriver.v (RTL Linux / pk debugging).

    python3 patch_sampler.py <generated-src/.../gen-collateral>
Prints every 2^21 cycles: hart PC, privilege, sie, wfi; NPU frontend state, active engine, descriptors done,
error bits, DMA bytes read/written, TLB misses, fault flag. Verilator does not track TestDriver.v as a
dependency: remove generated-src/<config>/<config> before `make` so the model is re-verilated.
"""
import sys
G = sys.argv[1]
p = G + "/TestDriver.v"; s = open(p).read()
for tag in ("  // PC + NPU state sampler", "  // PC sampler"):  # re-patching replaces an earlier sampler
    if tag in s:
        i = s.index(tag); j = s.rindex("endmodule"); s = s[:i] + s[j:]
T = "testHarness.chiptop0.system.tile_prci_domain.element_reset_domain_rockettile"
C = T + ".core"; N = T + ".npu"
add = "\n  // PC + NPU state sampler for RTL debugging: every 2^21 cycles\n  reg [63:0] pcs_cnt = 0;\n  always @(posedge clock) begin\n    pcs_cnt <= pcs_cnt + 1;\n    if (pcs_cnt[20:0] == 21'd0)\n"
add += ('      $display("[PC] %%0d pc=%%h prv=%%0d sie=%%0d wfi=%%0d npu: st=%%0d act=%%0d descs=%%0d err=%%h rd=%%0d wr=%%0d tlbm=%%0d flt=%%0d", '
        'pcs_cnt, %s.ex_reg_pc, %s.csr.reg_mstatus_prv, %s.csr.reg_mstatus_sie, %s.csr.reg_wfi, %s.state, %s.active, %s.perfDescs, '
        '%s.err, %s.dma.bytesRd, %s.dma.bytesWr, %s.dma.tlbMisses, %s.dma.fault);\n  end\n') % (C, C, C, C, N, N, N, N, N, N, N, N)
# detail line: copy engine and per-client DMA state (read clients 0..6, write clients 0..2)
E = N + ".copyE"; D = N + ".dma"
fmt = "[NPU] ce: st=%0d req=%0d done=%0d idxH=%0d idxS=%0d"
args = [E + ".state", E + ".reqRow", E + ".doneRow", E + ".idxHave", E + ".idxReqSent"]
for c in range(7):
    fmt += " r%d:a=%%0d l=%%0d rob=%%0d q=%%0d/%%0d/%%0d" % c
    args += [D + ".rst_%d_active" % c, D + ".rst_%d_lines" % c, D + ".robCount_%d" % c,
             D + ".metaQ_%d.enq_ptr_value" % c, D + ".metaQ_%d.deq_ptr_value" % c, D + ".metaQ_%d.maybe_full" % c]
for c in range(3):
    fmt += " w%d=%%h" % c
    args += [D + ".wInUse_%d" % c]
add = add.replace("  end\n", "") + "    if (pcs_cnt[20:0] == 21'd0)\n      $display(\"" + fmt + "\", " + ", ".join(args) + ");\n  end\n"
j = s.rindex("endmodule"); open(p, "w").write(s[:j] + add + s[j:])
print("patched")
