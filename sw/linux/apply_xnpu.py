#!/usr/bin/env python3
"""Apply the Xnpu kernel support to a Linux source tree (idempotent).
  * Kconfig option RISCV_XNPU
  * start_thread(): user tasks get sstatus.XS = Initial so the custom-0 NPU
    instructions are legal in U-mode (Rocket traps RoCC instructions when XS = 0)
  * switch_mm(): before changing address space, drain the NPU (npu.fence) and
    flush its TLB, so queued descriptors never execute under another process's
    page tables and stale translations never survive a switch.
usage: apply_xnpu.py <linux-src>"""
import sys

root = sys.argv[1]


def edit(path, old, new, marker):
    p = f"{root}/{path}"
    s = open(p).read()
    if marker in s:
        return
    if old not in s:
        raise SystemExit(f"anchor not found in {path}")
    open(p, "w").write(s.replace(old, new, 1))


edit("arch/riscv/Kconfig", "config 64BIT\n\tbool\n",
     "config RISCV_XNPU\n\tbool \"Xnpu custom-0 NPU (RoCC) support\"\n\thelp\n"
     "\t  Give user tasks access to the custom-0 NPU instructions and quiesce\n"
     "\t  the NPU on address-space switches.\n\nconfig 64BIT\n\tbool\n", "RISCV_XNPU")

edit("arch/riscv/kernel/process.c", "\tregs->epc = pc;\n\tregs->sp = sp;\n",
     "\tregs->epc = pc;\n\tregs->sp = sp;\n#ifdef CONFIG_RISCV_XNPU\n"
     "\tregs->status |= SR_XS_INITIAL;\t/* Xnpu: custom-0 NPU usable from U-mode */\n#endif\n", "Xnpu: custom-0")

edit("arch/riscv/mm/context.c", "\tmembarrier_arch_switch_mm(prev, next, task);\n",
     "\tmembarrier_arch_switch_mm(prev, next, task);\n#ifdef CONFIG_RISCV_XNPU\n"
     "\t/* Xnpu: drain queued NPU work of the outgoing mm, then drop its translations */\n"
     "\tif (prev) {\n"
     "\t\tunsigned long st;\n"
     "\t\tcsr_set(CSR_STATUS, SR_XS_INITIAL);\n"
     "\t\tasm volatile(\".insn r CUSTOM_0, 4, 3, %0, x0, x0\" : \"=r\"(st) :: \"memory\");\n"
     "\t\tasm volatile(\".insn r CUSTOM_0, 3, 5, x0, %0, %1\" :: \"r\"(0UL), \"r\"(2UL) : \"memory\");\n"
     "\t\t(void)st;\n"
     "\t}\n#endif\n", "Xnpu: drain")
print("Xnpu kernel support applied")
