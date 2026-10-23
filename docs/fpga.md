# FPGA prototype (VCU128, xcvu37p)

The SoC RTL (Chipyard `ChipTop`: Rocket RV64GC + NPU + inclusive L2 + UART) runs on an AMD VCU128
board (Virtex UltraScale+ HBM, xcvu37p-fsvh2892-2L). The board is in a Linux laptop's M.2 slot (PCIe
Gen2 x4 link) with a USB cable to its FT4232H (JTAG + UARTs). Bitstreams are built with Vivado 2022.1
on the lab server; the laptop programs the board and runs the host tool.

## Structure

```
 laptop ── PCIe Gen2 x4 ──► XDMA ──┐                        ┌──► DDR4 4 GB (72-bit, ECC)      [ddr]
                                   ├─► SmartConnect ─────────┤
 ChipTop AXI4 memory port (64b) ───┘   (+ address shim)      └──► HBM 8 GB + DDR4 4 GB        [hbm]
                                   └─► M_FBUS ──► ChipTop front-bus AXI4 slave (coherent, via the L2)
 laptop ── USB ── FT4232H: JTAG (programming), UART0 ◄──► ChipTop UART (115200)
 XDMA AXI-Lite BAR ──► GPIO: SoC reset, custom_boot, status (memory ready, link, layout id)
```

* `npu/rtl/chipyard/NpuConfigs.scala`: `NpuFpgaConfig` (the P&R'd NpuLinuxConfig SoC, buses at
  50 MHz, 2 GB, front-bus slave port, no serial-tl) and `NpuFpgaBigConfig` (the same with 12 GB).
* `fpga/vcu128/bd.tcl` (block design), `top.v` (ChipTop + shell, reset/boot synchronisers, address
  shim: memory offset = SoC physical − 0x8000_0000), `vcu128*.xdc`, `build.tcl`, `run.sh`.
* `fpga/host/vcu128.py` (laptop, Python stdlib): `program` (JTAG, then re-enumerates PCIe by removing
  and rescanning the root port so the kernel re-sizes its memory window, loads the XDMA driver),
  `memtest`, `run ELF` (loads an HTIF ELF straight into memory while the SoC is in reset, starts hart 0
  with the custom-boot pin, then serves HTIF syscalls by polling `tohost` through the coherent
  front-bus window), `boot` (raw images / ELFs, then UART console), `uart`.
* The Xilinx XDMA reference driver (dma_ip_drivers) builds on the laptop's kernel 7.2 after replacing
  the Makefile's `$(src)`-relative include path (kbuild now passes `src` relative to the tree).

Bare-metal programs built for the Verilator harness (libgloss HTIF) run unchanged: the host plays
the role of the simulator's front-end server.

## Bring-up results

Shell-only build (`run.sh shell_v1 NONE`, no SoC; the UART is looped back and the front-bus window
is a scratch register):

| Item | Result |
|---|---|
| Timing | all constraints met (WNS +0.070 ns) |
| Resources | 42k LUTs (3.2 %), 57k FFs, 63.5 BRAM tiles; 7.4 W estimated |
| PCIe | enumerates as 10ee:9034 at 5 GT/s x4 after JTAG programming + root-port rescan |
| DDR4 | calibrates; 256 MB random-data DMA write + read-back bit-exact, top 1 MB of the 4 GB too |
| DMA bandwidth (host ↔ DDR4) | 1.60 GB/s write, 1.07 GB/s read (Python `pwrite`/`pread`, 8 MB chunks) |
| UART | FT4232H interface 1 (`…-if01-port0`) loops back through the FPGA |

### SoC on the board (`NpuFpgaConfig`, 2 GB DDR4, 50 MHz; `run.sh soc_v1 NpuFpgaConfig 50 impl ddr`)

| Item | Result |
|---|---|
| Timing | met at 50 MHz (WNS +0.030 ns, all clocks) |
| Resources (SoC + shell) | 353k LUTs (27 %), 174k FFs (6.7 %), 115 BRAM tiles, 16 URAM, 202 DSPs; 8.4 W estimated |
| Bare-metal regression (`fpga/host/regress.sh`, HTIF over PCIe) | **all PASS**: tiny Qwen3.5 `npu-llm` tokens `73 489 503 405 782 509 490 889` **identical to RTL simulation and host emulation**; test_hello, test_copy, test_gemm, test_vec, test_mlp, test_waitr (`docs/results/fpga/regress_soc_v1.log`) |
| Linux | OpenSBI 1.6 + Linux 6.12 boot to the initramfs shell; `/bin/npu_gemm`, `npu_mlp`, `npu_vec` PASS from user space (NPU on Sv39 virtual addresses); riscv64 `npu-llm` (tiny Qwen3.5): tokens identical, 122.8 tok/s real time at 50 MHz (`docs/results/fpga/linux_boot_soc_v1.log`) |
| `test_mtime` | 1000 core cycles per 50 kHz timer tick (as the device tree says) |

Cycle counts against the Verilator harness (fixed-latency memory model, same RTL):

| Test | RTL simulation | FPGA (DDR4 through SmartConnect) |
|---|---|---|
| cold GEMV 256×1024 | 19,441 | 20,009 (+3 %) |
| warm GEMV | 6,397 | 6,407 |
| GEMM M=8 N=64 K=512 | 4,344 | 7,946 (+83 %) |
| MLP block T=4 | 48,810 | 81,823 (+68 %) |
| tiny Qwen3.5 decode (tok/s at 1 GHz-equivalent) | 5,190 | 2,485 |

The read-streaming GEMVs match; the write-heavy work (GEMM output, MLP) is slower on the board, so the
FPGA memory path costs more SoC cycles per write-back than the simulator's model — investigated below.
