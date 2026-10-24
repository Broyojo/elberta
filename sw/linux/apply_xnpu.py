#!/usr/bin/env python3
"""Apply the Xnpu kernel support to a Linux source tree (idempotent).
  * Kconfig option RISCV_XNPU
  * start_thread(): user tasks get sstatus.XS = Initial so the custom-0 NPU
    instructions are legal in U-mode (Rocket traps RoCC instructions when XS = 0)
  * switch_mm(): before changing address space, drain the NPU (npu.fence) and
    flush its TLB, so queued descriptors never execute under another process's
    page tables and stale translations never survive a switch.
  * every CPU TLB flush (__flush_tlb_range: munmap, mprotect, migration, unmap batches; flush_tlb_all) also
    flushes the NPU TLB and DMA page cache of the harts in the mask (npu.cfg TLB_FLUSH, an immediate instruction).
    Without it the NPU kept translations of unmapped buffers within a process: when the allocator unmapped a block
    and the next mmap reused its virtual addresses, NPU reads and writes went to the old physical pages (PyTorch on
    the FPGA SoC: scalar operands read as stale data, VXU-written GEMM inputs lost)
  * pte_mkdevmap() also sets _PAGE_SPECIAL (as on x86 and arm64): RISC-V 6.12 marks FS-DAX PTEs devmap only, so
    vm_normal_page() treats ZONE_DEVICE pages as normal pages when a DAX mapping is torn down ("Bad page map",
    negative MM_FILEPAGES; found with the FPGA's DAX-mapped model files)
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


edit("arch/riscv/include/asm/pgtable.h",
     "static inline pte_t pte_mkdevmap(pte_t pte)\n{\n\treturn __pte(pte_val(pte) | _PAGE_DEVMAP);\n}\n",
     "static inline pte_t pte_mkdevmap(pte_t pte)\n{\n\t/* devmap PTEs are special (vm_normal_page() must skip them), as on x86 / arm64 */\n"
     "\treturn __pte(pte_val(pte) | _PAGE_DEVMAP | _PAGE_SPECIAL);\n}\n", "devmap PTEs are special")
edit("arch/riscv/include/asm/pgtable.h",
     "static inline pmd_t pmd_mkdevmap(pmd_t pmd)\n{\n\treturn pte_pmd(pte_mkdevmap(pmd_pte(pmd)));\n}\n",
     "static inline pmd_t pmd_mkdevmap(pmd_t pmd)\n{\n\treturn __pmd(pmd_val(pmd) | _PAGE_DEVMAP);\t/* (PMDs: devmap bit only) */\n}\n",
     "(PMDs: devmap bit only)")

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
     "\t\tasm volatile(\".insn r CUSTOM_0, 4, 3, %0, x0, x0\\n\\tmv %0, %0\\n\\tfence rw, rw\" : \"=r\"(st) :: \"memory\");"
     "\t/* mv: wait for the reply */\n"
     "\t\tasm volatile(\".insn r CUSTOM_0, 3, 5, x0, %0, %1\" :: \"r\"(0UL), \"r\"(2UL) : \"memory\");\n"
     "\t\t(void)st;\n"
     "\t}\n#endif\n", "Xnpu: drain")
edit("arch/riscv/mm/tlbflush.c", "#include <asm/mmu_context.h>\n",
     "#include <asm/mmu_context.h>\n\n#ifdef CONFIG_RISCV_XNPU\n"
     "/* Xnpu: the NPU caches translations of the hart's page tables (DMA TLB + per-client page cache); drop them\n"
     " * with every CPU TLB flush (npu.cfg TLB_FLUSH is an immediate instruction: it does not wait for queued work) */\n"
     "static void xnpu_local_flush(void *unused)\n{\n"
     "\tcsr_set(CSR_STATUS, SR_XS_INITIAL);\n"
     "\tasm volatile(\".insn r CUSTOM_0, 3, 5, x0, %0, %1\" :: \"r\"(0UL), \"r\"(2UL) : \"memory\");\n}\n"
     "#endif\n", "Xnpu: the NPU caches translations")
edit("arch/riscv/mm/tlbflush.c",
     "\t\ton_each_cpu_mask(cmask, __ipi_flush_tlb_range_asid, &ftd, 1);\n\t}\n\n\tput_cpu();\n",
     "\t\ton_each_cpu_mask(cmask, __ipi_flush_tlb_range_asid, &ftd, 1);\n\t}\n"
     "#ifdef CONFIG_RISCV_XNPU\n\tif (cpumask_any_but(cmask, cpu) >= nr_cpu_ids)\n\t\txnpu_local_flush(NULL);\n"
     "\telse\n\t\ton_each_cpu_mask(cmask, xnpu_local_flush, NULL, 1);\t/* Xnpu: NPU TLBs */\n#endif\n\n\tput_cpu();\n",
     "Xnpu: NPU TLBs")
edit("arch/riscv/mm/tlbflush.c",
     "\telse\n\t\ton_each_cpu(__ipi_flush_tlb_all, NULL, 1);\n}\n",
     "\telse\n\t\ton_each_cpu(__ipi_flush_tlb_all, NULL, 1);\n"
     "#ifdef CONFIG_RISCV_XNPU\n\ton_each_cpu(xnpu_local_flush, NULL, 1);\t/* Xnpu: all NPU TLBs */\n#endif\n}\n",
     "Xnpu: all NPU TLBs")
# trees patched before the drain waited for the fence reply
edit("arch/riscv/mm/context.c",
     "\t\tasm volatile(\".insn r CUSTOM_0, 4, 3, %0, x0, x0\" : \"=r\"(st) :: \"memory\");\n",
     "\t\tasm volatile(\".insn r CUSTOM_0, 4, 3, %0, x0, x0\\n\\tmv %0, %0\\n\\tfence rw, rw\" : \"=r\"(st) :: \"memory\");"
     "\t/* mv: wait for the reply */\n", "mv: wait for the reply")
# RTL simulation: the RISC-V timer's 100-tick minimum delta makes every idle wait cost ~100k cycles,
# which dominates boot time in a 15k cycles/s simulator.  1 tick is still a valid programming.
import os
if os.environ.get("SIM_FAST_TIMER"):
    p = f"{root}/drivers/clocksource/timer-riscv.c"
    s = open(p).read()
    s = s.replace("clockevents_config_and_register(ce, riscv_timebase, 100, ULONG_MAX);",
                  "clockevents_config_and_register(ce, riscv_timebase, 1, ULONG_MAX);")
    open(p, "w").write(s)
else:
    p = f"{root}/drivers/clocksource/timer-riscv.c"
    s = open(p).read()
    s = s.replace("clockevents_config_and_register(ce, riscv_timebase, 1, ULONG_MAX);",
                  "clockevents_config_and_register(ce, riscv_timebase, 100, ULONG_MAX);")
    open(p, "w").write(s)
print("Xnpu kernel support applied")
