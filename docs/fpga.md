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

### Real models on the board (`NpuFpgaBigConfig`, 8 GB HBM + 4 GB DDR4, 50 MHz)

`socbig_v2`: the first HBM build took the HBM clocks from the board's 300 MHz sysclk1 and never reported
HBM ready (the SmartConnect then stalled every port; DDR4 calibration, read over JTAG from the lab server's
Vivado through an ssh reverse tunnel to the laptop's hw_server, had passed). With the HBM reference / APB
clocks from the DDR4 IP's MMCM (100 MHz) and its AXI port on the DDR4 UI clock (300 MHz), both stacks come up;
4 MB random-data DMA checks pass at the bottom and top of the HBM and of the DDR4 window.

Linux gets 4 GB of RAM; the other 8 GB are a device-tree `pmem-region` holding an ext4 image of the model
(`fpga/host/mkmodels.sh`), mounted with `dax=always` on `/models`, so `npu-llm` maps the weights in place
(no page-cache copy; the NPU reads them through its TLB). `/init` waits for the asynchronously probed
`pmem0` (5 s: the 8 GB of ZONE_DEVICE struct pages) and runs `/models/run.sh`
(`fpga/host/runs/chat.sh`: greedy chat generation, then MTP speculative decoding).

| Model (q4, 1 NPU of the small P&R'd configuration, 64-bit memory port) | Output | Prefill | Decode |
|---|---|---|---|
| Qwen3.5-0.8B (550 MB of weights per token) | **all 32 generated token ids identical to host emulation** (`1860 63393 3992 … 6103`): "On-device language models are useful because they allow models to learn language patterns directly from the user's own data without relying on expensive cloud infrastructure, which can be slow" | 25 tokens in 32.1 s | 0.36 tok/s (2.75 s = 138 M cycles per token: 4.0 B/cycle, the 8-byte memory port's limit) |

| Qwen3.5-0.8B, MTP speculative decoding (k = 3) | **all 32 token ids identical to host emulation's MTP run** (1.82 tokens per step, 17 steps, as there) | 25 tokens in 36.1 s | 0.15 tok/s: on this small NPU the drafts and the 4-token verification GEMMs cost more than the weight stream they save |
| Qwen3.5-2B / 4B / 9B | `NPU error status 2` (NPU_ERR_ENGINE) in the first prefill graph | — | — |

At 1 GHz the same cycle counts give 7.3 tok/s for this smallest NPU / narrowest memory port; the
product-size tile with a 64-byte port (`NpuFpgaPerfConfig`) is the next build.

The larger models stop because this SoC is NpuLinuxConfig's NPU, whose A buffer is 4 KB per row
(`abufBytes = 4096`, chosen to keep the Linux RTL simulations small): the GEMM engine correctly rejects
a command whose A row (K × element size) does not fit, and the 2B model's FP32 GEMMs over its hidden size
(K = 2048 → 8 KB) are the first such. `npu-llm` assumes the default 16 KB and never splits K; the 0.8B
model (hidden size 1024: exactly 4 KB) fits. The product configuration (16 KB, `NpuFpgaPerfConfig`) runs
them. Both halves of the fix now exist. The NPU reports its A-buffer size in a capability word
(`npu.perf` 15), and libnpu and npu-llm size their K chunks from it. Newer RTL also splits long reductions
in the sequencer itself: see architecture.md, *Long reductions*. That needs a new bitstream; the bitstream
above predates both, so on it `NPU_ABUF_BYTES=4096` selects the software split.

**Kernel bug found and fixed.** RISC-V Linux 6.12's `pte_mkdevmap()` sets only `_PAGE_DEVMAP`; x86 and
arm64 also set the special bit. Without it `vm_normal_page()` treats FS-DAX (ZONE_DEVICE) pages as normal
pages when a mapping is torn down: `BUG: Bad page map` (mapcount −1), `Bad rss-counter state MM_FILEPAGES`
(−65,536 for four 64 MB mappings, `sw/linux/apps/dax_probe.c`), and the page accounting is corrupted. It
changed results: the MTP run that followed the greedy run on the unpatched kernel diverged from host
emulation at token 21 (19 steps); with `pte_mkdevmap()` also setting `_PAGE_SPECIAL`
(`sw/linux/apply_xnpu.py`) both runs are bit-exact and `dmesg` is clean.


### Product-size NPU tile (`NpuFpgaPerfConfig`: mt 4 × nt 8, 16 vector lanes, 512-bit system bus, 4 L2 banks / 2 MB, one 64-byte memory port, 12 GB; 50 MHz)

| Item | Result |
|---|---|
| Timing / resources | met at 50 MHz (WNS +0.020 ns); 775k LUTs (59.5 %), 283k FFs, 252 BRAM tiles, 128 URAM |
| Bare-metal regression | **all PASS**, tiny Qwen3.5 tokens identical (`docs/results/fpga/regress_socperf_v2.log`) |
| cold GEMV 256×1024 (W4A8, from HBM) | 4,295 cycles: **34.3 weight bytes/cycle** (small NPU: 7.4) |
| warm GEMV / GEMM M=8 | 3,343 cycles (44.1 B/cycle) / 1,271 cycles (206 MACs/cycle) |
| MLP block T=4 | 24,890 cycles (small NPU: 81,823) |
| tiny Qwen3.5 decode | 6,028 tok/s at 1 GHz-equivalent |

**Qwen3.5 0.8B → 9B on the product tile, Linux 6.12, weights DAX-mapped from the pmem region**
(`fpga/host/runs/chat.sh`: chat prompt "Explain in two sentences why on-device language models are useful.",
32 tokens greedy, then MTP k = 3). **All eight runs produce token ids identical to host emulation**, including
the MTP step counts (`docs/results/fpga/qwen_runs_socperf_v2.json`, `..._vs_host.json`).

| Model (q4) | Mode | Prefill 25 tok @ 50 MHz | Decode 32 tok @ 50 MHz | Steps | Tokens / step | M cycles / token | Weight B / cycle (per step) | tok/s at 1 GHz (same cycles) |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | greedy | 2.6 s | 16.8 s | 31 | 1.00 | 27.1 | 20.3 | 36.9 |
| Qwen3.5-0.8B | mtp | 3.3 s | 23.4 s | 17 | 1.82 | 37.8 | 8.0 | 26.5 |
| Qwen3.5-2B | greedy | 4.3 s | 34.3 s | 31 | 1.00 | 55.4 | 23.7 | 18.1 |
| Qwen3.5-2B | mtp | 5.8 s | 36.7 s | 14 | 2.21 | 59.2 | 10.0 | 16.9 |
| Qwen3.5-4B | greedy | 11.6 s | 79.9 s | 31 | 1.00 | 128.9 | 20.8 | 7.8 |
| Qwen3.5-4B | mtp | 13.7 s | 68.8 s | 14 | 2.21 | 110.9 | 10.9 | 9.0 |
| Qwen3.5-9B | greedy | 17.3 s | 129.1 s | 31 | 1.00 | 208.2 | 23.9 | 4.8 |
| Qwen3.5-9B | mtp | 20.6 s | 108.2 s | 14 | 2.21 | 174.5 | 12.9 | 5.7 |

9B greedy text: "On-device language models eliminate the need for constant internet connectivity, ensuring
that sensitive data remains private and processing continues seamlessly even in offline environments. By
running locally, they".

The decode step streams the weights at 24–27 B/cycle, well below the 64-byte port (and below the 34 B/cycle
of the short `test_gemm` GEMV); `test_tpcold` with one NPU measures 29.1 B/cycle cold (4.7 MB W4A8 GEMV)
with a 45-cycle load latency on this build. 29 B/cycle × 45 cycles ≈ 1.3 KB ≈ 20 lines in flight: the
stream is limited by outstanding memory reads somewhere between the NPU DMA (128 read slots) and the memory
port — at the product's LPDDR5X latency (~120 ns = 120 cycles at 1 GHz) the same window would give only
~11 B/cycle per tile, so this limiter decides the product's decode rate (investigated next).


### Performance model against the board (`model/fpga_calib.py`)

The analytic model (`model/hw.py`), set up as the board (50 MHz, 4×8 MXU, 16 lanes, one 64-byte port, the weight
stream the build reaches, a 44-cycle memory latency and that RTL's row-serial GEMM epilogue), against the per-op
decode profile of `socperf_v3` with 2 MB pages (`docs/results/fpga/model_vs_fpga.json`), M cycles per token,
measured / model:

| Model | Total | LM head | Weight GEMMs | DeltaNet | Attention | Other VXU |
|---|---|---|---|---|---|---|
| Qwen3.5-2b | 50.7 / 50.0 (-1.4 %) | 17.9 / 16.7 | 23.8 / 23.8 | 8.3 / 8.7 | 0.1 / 0.1 | 0.5 / 0.7 |
| Qwen3.5-4b | 118.4 / 111.4 (-5.9 %) | 23.1 / 21.8 | 67.9 / 64.9 | 26.1 / 23.1 | 0.3 / 0.2 | 0.9 / 1.4 |
| Qwen3.5-9b | 178.4 / 169.7 (-4.9 %) | 37.3 / 31.4 | 113.1 / 113.0 | 26.4 / 23.1 | 0.3 / 0.2 | 1.3 / 2.0 |

What changed in the model to get here: the DeltaNet state op is no longer `max(...)` of its parts (the descriptors
run one after another), its state GEMM `[k;q]·S` (M = 2) is charged its MXU issue steps (×2, RTL unit test), and the
rank-1 update is charged per resident block of the GEMM epilogue (fixed cycles + rows × steps + the old-C latency,
an L2 hit when a layer's state fits; RTL unit tests at latency 1 / 40 / 150 within 3 %); the board has one DMA port
(the model had derived two from its bandwidth). The earlier comparison (`socperf_v2`, whole steps only) was off by
1.35–2×: the TLB walks of 4 KB-mapped weights, the request-queue-bound stream and the DeltaNet epilogue, all
three now measured and either fixed or modelled.

### Read-skid fix on the board (`socperf_v3`: the product tile with the 3-line DMA read skid; 50 MHz, met, WNS +0.015 ns)

| Item | v2 | v3 |
|---|---|---|
| Bare-metal regression | PASS | **PASS**, tiny Qwen3.5 tokens identical |
| tiny Qwen3.5 decode (1 GHz-equivalent) | 6,028 tok/s | 6,595 tok/s (+9 %) |
| warm GEMV 256×1024 | 44.1 B/cycle | 47.6 B/cycle |
| cold W4A8 stream (`test_stream`, 1.1 MB from HBM) | 36.0 B/cycle | 35.9 B/cycle |
| cold W4A8 GEMV (`test_tpcold1`, 4.7 MB) | 29.1 B/cycle | 28.9 B/cycle |
| load latency (dependent misses) | 45 cycles | 44 cycles |

The cold stream does not move: on the board the limit is the DMA request queue (4 requests in flight per read
client, i.e. 32 lines of weights and 4 lines of scales), found with the product-latency simulation
(`docs/results/rtl_stream_latency.log`: at ~112 cycles the stream fell to 20.8 B/cycle, and to 51.1 B/cycle with a
32-entry queue). `socperf_v4` carries that fix and raises the shell's memory-port acceptance to 32 reads.

### Request-queue fix on the board (`socperf_v4`: v3 + 32-entry DMA request queues + VXU program-cache flush; 50 MHz, met, WNS +0.031 ns)

| Item | v3 | v4 |
|---|---|---|
| Bare-metal regression | PASS | **PASS**, tiny Qwen3.5 tokens identical (6,458 tok/s at 1 GHz-equivalent) |
| cold W4A8 stream (`test_stream`, 1.1 MB from HBM) | 35.9 B/cycle | **51.3 B/cycle (+43 %, 0.80 × 64)** |
| cold W4A8 GEMV (`test_tpcold1`, 4.7 MB) | 28.9 B/cycle | **40.1 B/cycle** (52.1 split by columns) |
| cold GEMV 256×1024 (`test_gemm`) | — | 3,144 cycles (46.9 B/cycle) |
| MLP block T=4 | — | 15,941 cycles |
| npu copy2d 2 MB | 23.6 B/kcycle | 23.8 B/kcycle each way |
| Resources | 775k LUTs | 771k LUTs (59 %), 288k FFs, 252 BRAM tiles |

The stream now matches the product-latency RTL simulation (51.1 B/cycle, `docs/results/rtl_stream_latency.log`)
and the performance model's port assumption.

### GEMM epilogue ring on the board (`socperf_v5`: v4 + old-C ring epilogue + DMA hit under miss; 50 MHz, met, WNS +0.038 ns)

| Item | v4 | v5 |
|---|---|---|
| Bare-metal regression | PASS | **PASS**, tiny Qwen3.5 tokens identical |
| tiny Qwen3.5 decode (1 GHz-equivalent) | 6,458 tok/s | **7,253 tok/s (+12.3 %**; the SoC RTL regression showed +12 %) |
| GEMM M=8 / MLP block T=4 | 978 / 15,941 cycles | 887 / 15,458 cycles |
| cold W4A8 stream / cold GEMV (`test_stream`, `test_tpcold1`) | 51.3 / 40.1 B/cycle | 51.5 / 40.0 B/cycle (unchanged) |

### VXU register-file read gating on the board (`socperf_v6`: v5 + VRF bank reads only for an issuing uop's operands; 50 MHz, met, WNS +0.057 ns)

The gate-level power run showed the 16 VRF banks read on every cycle (0.50 of 0.66 W idle at 1 GHz); v6 is the same SoC
with the gated reads. A power fix must not change function or timing, and on the board it does neither:

| Item | v5 | v6 |
|---|---|---|
| Bare-metal regression | PASS | **PASS**, tiny Qwen3.5 tokens identical |
| GEMM M=8 / MLP block T=4 | 887 / 15,458 cycles | 881 / 15,471 cycles |
| cold W4A8 stream (`test_stream`) | 51.5 B/cycle | 51.5 B/cycle |
| Qwen3.5-0.8B greedy, 32 tokens (Linux, `linux-prof5.elf`) | NPU busy 471.25 M cycles | 471.50 M (+0.05 %) |
| the same with MTP k = 3 / the profiled run | 724.65 M / 228.55 M | 725.70 M (+0.14 %) / 228.59 M (+0.02 %) |
| generated text, all three runs | – | **identical to v5** |

Bytes read and written and descriptor counts are identical; the busy-cycle differences are within run-to-run TLB-miss
variation (2.49 M vs 2.55 M misses in the greedy run). Logs: `docs/results/fpga/v6/`.

### GEMM operand-buffer read gating on the board (`socperf_v7`: v6 + A / SA / B / SB bank reads only on their own step; 50 MHz, met, WNS +0.019 ns)

The NPU-active PrimeTime run put the GEMM B buffers at 96.5 mW of 0.50 W: every MXU step read all A / SA / B / SB banks.
v7 reads a bank only on its row-tile / column-group step, for rows below M, and only when its 64-byte word changes
(`Gemm.scala`; RTL regression cycle counts unchanged). On the board:

| Item | v6 | v7 |
|---|---|---|
| Bare-metal regression | PASS | **PASS**, tiny Qwen3.5 tokens identical |
| GEMM M=8 / MLP block T=4 | 881 / 15,471 cycles | 896 / 15,487 cycles |
| cold W4A8 stream (`test_stream`) | 51.5 B/cycle | 51.5 B/cycle |
| Qwen3.5-0.8B greedy, 32 tokens (Linux, `linux-prof5.elf`) | NPU busy 471.50 M cycles | 471.40 M (−0.02 %) |
| the same with MTP k = 3 / the profiled run | 725.70 M / 228.59 M | 725.52 M (−0.02 %) / 228.66 M (+0.03 %) |
| generated text, all three runs | – | **identical to v6** |

Bytes, descriptors and steps are identical. The small bare-metal tests move by ±15 cycles between builds (v5 / v6 / v7 GEMM:
887 / 881 / 896) with DRAM refresh and controller state at the start of the test; the RTL simulation of the same tests,
which has a fixed memory model, gives identical cycle counts with and without the gating. Logs: `docs/results/fpga/v7/`.

### Long reductions and 21k-token context on the board (`socperf_v8`: v7 + sequencer GEMM K split, capability word, VXU pipeline registers, DMA reorder-buffer write gating; 50 MHz, met, WNS +0.028 ns)

| Item | Result |
|---|---|
| Bare-metal regression (`KSPLIT=1 host/regress.sh`) | **all PASS**, tiny Qwen3.5 tokens identical; `test_ksplit` bit-exact: a W4A8 ACCUM GEMM with K = 20,480 (two 16 KB chunks, β and bias once) in 4,986 cycles, and the attention P·V shape with K = 19,999 from a P-register |
| Capability word (`npu.perf` 15) | `4e5000011008040e`: 16 KB A buffer, 4 × 8 MXU, 16 lanes, K split |
| W4A8 weight stream (`test_stream`) | 51.5 B/cycle (unchanged: this build has the old DMA read path) |
| `test_pv` (4096 cached tokens, head size 256, 4 query heads per KV head) | P·V over the K × N V cache 15.1 B/cycle (int8), 7.9 (int4); with V transposed 45.8; QK 42.4. The same as the RTL simulation of that DMA (13.0 / 8.0 / 45.7 / 42.1, `docs/results/rtl_pv_dma.log`), which the new read path raises to 27.5 / 15.6 / 61.6 / 59.5 |
| **Qwen3.5-0.8B, 21,000-token prompt, 16 greedy tokens** | **token ids identical to host emulation** (`314 279 220 16 15 …`), the attention P·V over 21k tokens of int8 V running as two sequencer K chunks per head; prefill 3,239 s at 50 MHz; decode 26.2 M NPU cycles per token (25-token context: 15.2 M), 844 MB read per token, **38 tok/s at 1 GHz-equivalent** |

Before this build a single P·V descriptor could not reduce over more than one A buffer (16 KB: 16k tokens of
int8 KV), so the agentic task the cost model prices (21.75k tokens of context by its last turn) could not run.

The long-context decode step costs 11 M cycles more than at 25 tokens. The performance model, set up as the board,
predicts 18.9 M cycles per token (attention 3.0 M) against 26.2 M measured. One known part of the gap is that this
build reads the K × N V cache at 15 B/cycle where the model assumes the weight-stream rate (about +3 M cycles).
Address translation is not a material part: the counter `npu-llm` prints as "TLB misses" counts cycles a DMA request
waited on a page-table walk (814k over 15 steps, 0.2 % of busy cycles), and the weights were already on 2 MB DAX
pages. npu-llm's KV cache and score buffers were 4 KB malloc pages, and large runtime buffers are now 2 MB-aligned
mappings with transparent huge pages (`sw/libnpu/npu_runtime.cc`); `socperf_v9` below measures both and profiles the
step. Logs: `docs/results/fpga/v8/`.

### DMA read path on the board (`socperf_v9`: v8 + staged next request per read client, realigner without fill cycles, GEMM B request queues 128; 50 MHz, met, WNS +0.062 ns)

| Item | Result |
|---|---|
| Bare-metal regression (`KSPLIT=1 host/regress.sh`) | **all PASS** (gemm, vec, mlp, copy, waitr, ksplit) |
| W4A8 weight stream (`test_stream`) | 53.0 / 53.2 B/cycle cold / second pass (v8: 51.5 / 51.6) |
| `test_pv` second pass (v8 → v9; RTL simulation of this DMA in brackets) | P·V over the K × N V cache int8 15.1 → **23.7** (23.7), int4 8.0 → 11.9 (11.9); V transposed 45.8 → 47.1 (47.1); QK 42.4 → 47.6 (47.6). The board reproduces the simulation to 0.1 B/cycle. Cold first pass of the K × N int8 case: 12.3 |
| Qwen3.5-0.8B, 21,000-token prompt (4 KB pages for npu-llm's buffers, as v8) | token ids identical to v8 and host emulation; decode 26.6 M cycles per token (v8 26.2 M) |
| The same with npu-llm's large buffers on 2 MB transparent huge pages (`linux-v10.elf`) | identical tokens; decode 26.8 M cycles per token; walk-wait cycles 479k (4 KB: 944k); prefill **159.2 G NPU busy cycles = 3,184 s of the 3,187 s wall** (2.62 TB read) |

The faster K × N stream did not shorten the long-context decode, and huge pages did not either: the per-descriptor
profile of the decode steps at 21k context (`fpga/host/runs/longprof.sh`, `NL_HWPROF_GRAPHS` profiling only the
decode graph) puts **P·V at 8.96 M of 26.8 M cycles** (33 %), reading 130 MB per token at 14.5 B/cycle: twice the
64.5 MB of int8 V, because this tile's 32-column n-groups use half of each 64-byte line (every line is fetched by
two n-group passes), and at 21k tokens one head's V (5.4 MB) no longer fits the 2 MB L2, so the stream runs at
the cold rate (`test_pv` pass 0: 12.3 B/cycle). The headline MXU's n-groups are 128 int8 columns, two full lines
per K × N row (RTL engine test: the line rate). LM head 5.4 M (20 %), DeltaNet recurrence 2.7 M, weight GEMMs at
52–57 B/cycle, QK 1.5 M at 52.5 B/cycle.

**Prefill.** The 21k prefill is all NPU time. Profile of the 64-token chunk graph over a 4,096-token prompt
(`fpga/host/runs/pfprof.sh`; 234.5 M cycles per chunk against the performance model's 254.5 M):

| Part | M cycles per chunk | Read MB per chunk | Model (M cycles) |
|---|---|---|---|
| DeltaNet (chunked delta rule, short conv, recurrence, norms) | ~120 | ~1,580 | 162 |
| Attention (softmax 25.0, P·V 18.8, QK 4.6, rest 4) | ~52 | ~810 | 22 |
| Weight GEMMs (52–57 B/cycle) | ~44 | ~2,330 | 40 |
| Elementwise / norms | ~18 | ~110 | 26 |

Attention runs at 2.3× the model at a mean context of 2k, and its cost grows with the context, which is the
3,187 s against 2,164 s at 21k. Two causes. (1) The GEMM engine streams B once per block of mres × mt = 8 resident
A rows, and npu-llm batches prefill QK and P·V per query head with the chunk's 64 rows as M: each KV head's K and V
are streamed 32 times per chunk; the model read them once. (2) The f32 scores go through memory: QK writes S,
SOFTMAX (three VXU passes) rewrites it, QUANT_Q8_PRESCALE reads it and writes P' (~18 B per score), and the
softmax runs at 3 B/cycle on the VXU. The same structure made speculative verify read K once per query head and
V once per verify row; npu-llm now groups a verify step's query heads × rows per KV head (K and V once per resident
block, `docs/results/spec_grouped_verify.log`), and the performance model costs attention as issued
(`model/hw.py` `attn_prefill`). Logs: `docs/results/fpga/v9/`.

### Reorder-buffer read-ahead on the board (`socperf_v10`: v9 + four-line DMA reorder-buffer read-ahead; 50 MHz, met)

| Item | Result |
|---|---|
| Bare-metal regression (`KSPLIT=1 host/regress.sh`) | **all PASS** |
| W4A8 weight stream (`test_stream`) | **58.5 / 62.5 B/cycle** cold / second pass (v9 53.0 / 53.2; RTL simulation of this DMA 60.7 / 61.4) |
| `test_pv` second pass (v9 → v10; RTL simulation in brackets) | P·V over the K × N V cache int8 23.7 → **28.7** (27.5), D = 128 23.6 → 30.8 (30.7: the 32-byte-row limit of this tile), int4 11.9 → 15.7 (15.6); V transposed 47.1 → **61.9** (61.6); QK 47.6 → **59.6** (59.5). Cold first pass of the K × N int8 case 11.8 |
| Qwen3.5-0.8B, 21,000-token prompt, 2 MB huge pages (`linux-v10.elf`) | token ids identical to v8 / v9 / host emulation; decode **26.15 M** cycles per token (v9 26.8 M); prefill 158.6 G NPU cycles (159.2 G) |

The per-client stream now runs at the port's line rate on the board as in simulation (one 64-byte port: 61–62 B/cycle,
0.96 of it, the performance model's `port_eff`). The 21k decode barely moves because its largest item is the K × N
P·V that streams half-line rows from DRAM (V no longer fits the L2): the cold rate, 11.8 B/cycle, which the
read-ahead does not change. The decode profile at 21k (`v10_longprof.log`, 26.19 M cycles per token): P·V 9.00 M
(34 %, 14.5 B/cycle: unchanged), LM head 4.88 M at 58.7 B/cycle (v9 5.37 M at 53.3), weight GEMMs ~53 B/cycle, QK
1.54 M. Prefill (4,096-token prompt, `v10_pfprof.log`): 231.0 M cycles per 64-token chunk (v9 234.5 M); the read-ahead
helps its weight GEMMs and P·V (17.4 M, 26.5 B/cycle, was 18.8 M) while the DeltaNet chunk and the softmax are
compute-bound. Logs: `docs/results/fpga/v10/`.

### Registered VXU register-file read on the board (`socperf_v11`: v10 + VXU SR stage; 50 MHz, met, WNS +0.043 ns)

The v10 P&R's worst setup paths ran from the VXU register-file banks through the operand select into the lane ALUs
(−0.26 ns at 1 GHz). v11 registers the bank outputs in a new SR stage between the register read and the first execute
stage (`npu/rtl/src/main/scala/npu/core/Vxu.scala`: `bankReg`, the hazard and memo checks extended over the extra stage). On the board:

| Item | Result |
|---|---|
| Bare-metal regression (`KSPLIT=1 host/regress.sh`) | **all PASS** |
| W4A8 weight stream (`test_stream`) | 58.9 / 62.6 B/cycle cold / second pass (v10 58.5 / 62.5) |
| `test_pv` | every case within 0.3 % of v10 (V transposed 61.8, QK 59.6 B/cycle) |
| Qwen3.5-0.8B, `numerics.sh` (10 runs: greedy / MTP / n-gram, fp32 / fp16 state, fp16 scores, 3 profiled) | token ids, step and acceptance counts **identical to v10** in every run |
| Decode NPU cycles per step | +0.10 to +0.19 % (VEC descriptors 1.078 → 1.096 M per token, +1.7 %: one more cycle of dependent-uop latency; GEMM unchanged) |
| Prefill NPU cycles | +0.4 % |
| FPGA resources | LUTs 767.1 k (+0.3 %), registers 305.6 k (+3.0 %) |

Logs: `docs/results/fpga/v11/`. The same RTL goes through Fusion Compiler as `soc_linux_v12` (`NpuLinuxV12Config`).

### Two VXU engines on the board (`socperf_v17`: v16 + a second 16-lane engine, NPU_VF_ASYNC; 50 MHz, met; `linux-v25.elf`, `fpga/host/runs/batch_v25.sh`)

968.9 k LUTs and 391.6 k registers (v16: 766.7 k / 305.6 k).  On-board regression PASS with exact tiny2 tokens
(`docs/results/fpga/v17/v17_regress.log`); `test_veng` 1.89 × on a compute-bound VEC op, cycle for cycle the RTL
simulation (`v17_veng.log`).  Qwen3.5-9B batched MTP k = 3 with npu-llm splitting VEC ops over both engines against
one (`NL_VXU_ENGINES=1`), `docs/results/fpga/v17/v17_batch9_v25.log`, `model/fpga_calib.py v17b25`:

| B | one engine (M cycles/step) | two engines | change | model change | texts |
|---|---|---|---|---|---|
| 4 | 433.2 | 409.0 | −5.6 % | −6.7 % | identical |
| 16 | 1563.1 | 1470.8 | −5.9 % | −7.4 % | identical |
| 32 | 3126.5 | 2946.4 | −5.8 % | −7.4 % | identical |

The model overstates the gain because it charges the board's other VXU ops 22 % high at one engine; replaying the
one-engine profile descriptor by descriptor through the split rules predicts −6.2 %.  At the headline shape the same
replay, with the board's cycles per uop, gives 17.4 ms of VXU per verify step on four engines against the 15.7 ms the
model charges for their bytes (`docs/results/vxu_engines.log` §8).

Fewer VXU passes over the DeltaNet rows on the same board (`batch_v25.sh`; `v17_batch9_v26b.log`, `v17_batch9_v27.log`):
decode M cycles per step, one engine / two, B = 4 / 16 / 32:

| build | B = 4 | B = 16 | B = 32 | texts |
|---|---|---|---|---|
| linux-v25 | 433.2 / 409.0 | 1563.1 / 1470.8 | 3126.5 / 2946.4 | |
| linux-v26: the conv's SiLU in its readers, q into the chunk operand | 439.6 / 411.9 | 1588.1 / 1484.7 | 3177.9 / 2968.8 | identical |
| linux-v27: + the k / q norms in one pass, both v-heads per descriptor | 430.3 / 407.5 | 1551.4 / 1464.3 | 3104.6 / 2927.5 | identical |

v26 ran four SiLUs per q / k element (two norm passes, two v-heads per k-head) against one, which the board's
compute-bound 16-lane VXU paid for; v27 runs one and is 0.4–0.7 % faster than v25.  On the headline the saving is in
the bytes (−9 % of the DeltaNet VXU traffic, `docs/cost_model.md` §6).

`npu-llm --shared-prefix` on the same board (linux-v28, `fpga/host/runs/batch_v28.sh`, `docs/results/fpga/v17/v17_batch9_v28.log`):
Qwen3.5-9B, 16 sequences sharing a 450-word context (1,191 prompt tokens each), batched MTP k = 3, the first 512
positions read once against not: texts identical in 13 of 16 (three part at near-ties, the P.V sum's two parts);
1495.3 against 1492.3 M cycles per step (+0.2 %, 6,985 descriptors per step against 4,921), 53.82 against 53.81 GB read.
The board shows no saving, as the model predicts for it: its tile keeps 8 query rows resident (mres x mt = 2 x 4), so the
shared GEMM's 16 x 4 x 4 = 256 rows stream the prefix 32 times, as 16 per-sequence GEMMs of 16 rows do.  The headline's
128 resident rows stream it 4 times instead of 32 (`docs/cost_model.md` §6).  This run also showed the kernel's RCU
stall warnings during the 530-token prompts' prefill (a blocking `npu.fence` holds the hart); `npurt::fence()` now polls
`npu.status` first on Linux.

### GEMM column-group skipping on the board (`socperf_v16`: v15 + NPU_CAPS_GSKIP; 50 MHz, met; `linux-v22.elf`, `fpga/host/runs/batch_v22.sh`)

On-board regression PASS (`docs/results/fpga/v16/`).  Qwen3.5-9B batched MTP k = 2: the chunk's dot products over 4
pairs per batch entry against one pair per entry (`NL_DOTS_GROUP=1`): texts identical (16 / 16, 32 / 32), steps
1182.2 / 2365.3 M cycles against 1178.8 / 2356.9 M (B = 16 / 32; the model −4.9 / −4.5 %).  On the board's 4 × 8
tile a pair's 7 rows already span two row tiles, so the grouped GEMM issues as many steps per pair (11.6 against
9.0 M cycles per step for the dot products, the padding rows' traffic) -- it pays on the headline's 16 × 32 tile
(RTL: 806 → 344 cycles per pair), and npu-llm now groups only where it saves issue steps (from the capability
word's mt and nt).

`--dn-lazy-r 4` (three DeltaNet updates pending, folded with the fourth; linux-v23, `fpga/host/runs/batch_v23.sh`,
`docs/results/fpga/v16/v16_batch9_v23.log`) against the default R = 2 on the same board: 1174.5 / 2348.3 against
1178.8 / 2356.0 M cycles per step at B = 16 / 32 (−0.4 / −0.3 %; the model −1.0 %), texts identical.  The default
stays R = 2.

k = 4 and the chunk's T × T factors by recurrence and forward sweep (linux-v24, `fpga/host/runs/batch_v24.sh`,
`docs/results/fpga/v16/v16_batch9_v24.log`, `model/fpga_calib.py v16b24`; linux-v23 for the previous build, `batch_k4.sh`,
`v16_batch9_k4.log`):

| | linux-v23 (decay mask, doubling inverse) | linux-v24 (recurrence, sweep) | model |
|---|---|---|---|
| step, B = 4 / 16 / 32 (M cycles) | 619.8 / 2018.8 / 4032.5 | 615.1 / 1998.9 / 3995.3 | 591.5 / 1931.6 / 3863.1 (−3.8 / −3.4 / −3.3 %) |
| texts | | identical to v23 (3 / 3 runs) | |

Per row on the board (profile, B = 16, k = 4, 512 pairs): `DECAY_STEP` 27 cycles, `TRI_NEG` 31 (the model's
estimates from their uop counts: 30 each), RANK1 ~10 per entry (19 estimated).  The profile also found the state
GEMM at 2 TD rows (k and q padded to TD = 8 at T = 5: M = 16, 9.6 k cycles per pair on the 4 × 8 tile against 2.7 k at
T = 2), which the model charged as 2 T; with that the k = 4 gap (−4.8 to −5.0 %) matches k = 1 and 2 (−3.0 to −4.1 %).  On
the headline's 16-row tile both are one row tile, so the headline does not move.  The rest of the gap: the LM head at
41.8 B/cycle against the model's 44.5 (its weights see one TLB miss per 3.3 KB on the board, the others one per 23 KB),
weight GEMMs −4.6 %, other VXU +22 % (the model high).  k = 1 with the dot products over 4 pairs per batch entry
against one: 1526.8 against 1531.1 M cycles per step at B = 32 (−0.3 %; DeltaNet −1.8 %), texts identical.

### The one-pass DeltaNet conv on the board (`socperf_v15`: v14 + VXU LD / ST row offsets, NPU_CAPS_LDOFF; 50 MHz, met; `linux-v21.elf`, `fpga/host/runs/batch_v21.sh`)

On-board regression PASS (`docs/results/fpga/v15/v15_regress.log`).  Qwen3.5-9B production numerics, batched MTP
k = 2, `--dn-lazy` (the default from linux-v21), the short conv as CONVT_3 + SILU against CONV2 + CONV2_SILU
(`NL_NO_LDOFF=1`; `docs/results/fpga/v15/v15_batch9_v21.log`, `model/fpga_calib.py v15b21`):

| | one-pass (CONVT) | two-pass (CONV2) |
|---|---|---|
| conv bytes read per step, B = 16 (profile) | 163.7 MB | 339.8 MB |
| conv NPU cycles per step, B = 16 | 21.8 M (CONVT 6.3 + SILU 15.4) | 24.1 M (4.8 + 19.3) |
| step, B = 16 / 32, measured (model) | 1185.2 / 2370.5 M (−5.1 / −4.7 %) | 1187.9 / 2375.5 M |
| texts | identical (16 / 16, 32 / 32) | |

The conv's reads halve; on the board's 16-lane VXU its SiLU is compute-bound, so the cycles fall only 10 %
(the headline's four 64-lane engines per tile are bound by the bytes: −0.70 GB per step, `docs/results/vxu_ldoff.log`).

### The DeltaNet verify as two GEMMs with A stored K × M (`socperf_v14`: v13 + NPU_GF_A_KM and its A prefetch; 50 MHz, met; `linux-v20.elf`, `fpga/host/runs/batch_v19.sh`)

The bitstream adds the GEMM's A operand stored K × M (the deferred verify's state update reads k d rows directly,
without the identity-GEMM transpose that took 229 of the 499 M DeltaNet cycles per step on v13) and `linux-v20`'s
npu-llm runs the chunk as two batched GEMMs instead of VXU chains, the short conv batched over the sequences and,
optionally, `--dn-lazy`.  The on-board regression passes with `test_akm` (`docs/results/fpga/v14/v14_regress.log`).
Qwen3.5-9B, production numerics, batched MTP k = 2 (`docs/results/fpga/v14/v14_batch9_v20.log`,
`model/fpga_calib.py v14b19`), NPU cycles per step:

| batch | measured | model | | with `--dn-lazy` measured | model | |
|---|---|---|---|---|---|---|
| 4 | 391.9 M | 370.1 M | −5.6 % | | | |
| 16 | 1226.7 M | 1147.0 M | −6.5 % | 1190.9 M | 1124.3 M | −5.6 % |
| 32 | 2453.2 M | 2303.8 M | −6.1 % | 2380.7 M | 2258.4 M | −5.1 % |

The model had been −18 to −22 % on v13 (DeltaNet measured 499 M cycles per step at B = 16 against 236 modelled);
on v14 the B = 16 profile's DeltaNet is 261.5 M against 231.7 (218.8 against 209.0 with `--dn-lazy`), the rest of
the step within a few percent per category except the LM head (+14 % measured) and attention (small at 30 tokens of
context).  `--dn-lazy` is 2.9–3.0 % faster per step with the texts unchanged (16 / 16 and 32 / 32 sequences), and is
npu-llm's default for batches of 4 or more since.

### The full GEMM epilogue on the board (`socperf_v13`: v12 + A prefetch for the next mBlock, MR-deep A queues, cross-batch prefetch, 183142b; 50 MHz, met, WNS +0.010 ns)

| Item | Result |
|---|---|
| Bare-metal regression (`KSPLIT=1 host/regress.sh`) | **all PASS** (the first attempt, right after programming, timed out on every PCIe access; reprogrammed, then PASS) |
| W4A8 weight stream / `test_pv` | 62.5 B/cycle second pass; P·V and QK as v12 |
| Qwen3.5-0.8B, `numerics.sh` (10 runs) | token ids, step and acceptance counts **identical to v12** in every run |
| Decode / prefill NPU cycles | −1.0 % / −1.1 % against v12 in every run |
| DeltaNet state update (per layer) | fp32 83.6 k → **75.3 k**, fp16 82.1 k → **74.1 k** cycles (v11: 110.7 k / 92.0 k) |
| Qwen3.5-9B, `numerics9.sh` (5 runs) | tokens and steps **identical to v12**; DeltaNet layers 7.92 → **7.47 M** cycles per token (fp32; v10 9.46 M: −21 % over the three epilogue steps), decode −0.35 % (the 9B's step is weight-stream bound) |
| MTP verify steps (`mtpprof.sh`) | 0.8B 16.9 M cycles (model 17.4 M, +3.3 %), 9B 134.2 M (model 134.3 M, **+0.1 %**) |

Model (`model/fpga_calib.py v13`, all three prefetches): decode −1.3 % / −2.4 % (0.8B), −2.9 % (9B); DeltaNet
2.58 M against 2.81 / 2.79 M per token (0.8B), 6.88 M against 7.47 / 7.37 M (9B). Logs: `docs/results/fpga/v13/`.

Batched decode of Qwen3.5-9B with the headline's numerics (fp16 state and scores, INT4 KV; `fpga/host/runs/batch_prod.sh`,
`model/fpga_calib.py v13batch`): B = 1 / 4 / 16 greedy, 123.4 / 153.9 / 389.0 M NPU cycles per step against the model's
121.0 / 149.8 / 375.5 M (**−2.0 / −2.7 / −3.5 %**), every sequence token-identical across batch sizes. 16 sequences
cost 3.15× one sequence per step (5.1× the throughput). The MTP runs of that script used a binary
without batched MTP and fell back to greedy; they are excluded (`v13_batch9.log`).

### Batched MTP of Qwen3.5-9B on the board (`socperf_v13`, `fpga/host/runs/batch_mtp.sh`, `batchprof.sh`)

npu-llm's batched speculative decoding (2 MTP drafts) with the production numerics (fp16 state and scores, INT4 KV),
four chat prompts cycled, 12 tokens per sequence. Four Linux images, each with a newer npu-llm:

| npu-llm (image) | B = 4 | B = 16 | B = 32 | descriptors per step (B = 16) | B = 16 arena |
|---|---|---|---|---|---|
| per-token DeltaNet state slots (`linux-v13`) | 450.3 M cycles/step | 1,456.7 M | out of memory (3.8 GB) | 9,710 | 2.60 GB |
| deferred verify per sequence (`linux-v14`) | 446.9 | 1,444.3 | stopped (B × T > Tmax) | 15,078 | 1.79 GB |
| deferred verify batched over (sequence, head) (`linux-v15`) | 451.0 | 1,463.5 | stopped (B × T > Tmax) | 5,774 | 1.79 GB |
| + 3 + TD-row conv windows, B × T verify rows (`linux-v17`) | 451.0 | 1,463.6 | **2,927.8** | 5,774 | **1.09 GB** |

Every run: 5 verify rounds for 12 tokens, 88 % of drafts accepted (85 % with the per-token states, 74 % with the
32k-row draft head); at B = 16 and 32 every sequence generates exactly the tokens of its prompt at B = 4, and B = 4
MTP the tokens of B = 4 greedy decoding (`v13_batch9.log`). B = 32 decodes 70.4 tokens per step.

The model (`model/fpga_calib.py v13mtpb`) is 19–23 % below every one of them. The per-descriptor profile
(`batchprof.sh`, `fpga_calib.py v13batchprof`) puts all of the difference in the DeltaNet layers (B = 16: 499 M cycles
measured against 215 M modelled; LM head, weight GEMMs, attention and the other VXU work within 15 %):

* the fix-up transposed k · d through an identity GEMM for every (sequence, head): 57 M of its 77 M cycles at B = 4,
  229 M at B = 16 (one FP32 MXU step per head_dim element). NPU_GF_A_KM (the GEMM's A operand stored K × M) removes
  it: functional model and npu-llm done, RTL in its unit regression;
* the verify chunk's small FP32 GEMMs cost far more per pair than their arithmetic (RTL unit testbench, 16 × 32 tile:
  ~600 cycles for a 4 × 4 × 128 product, ~130 for 4 × 128 × 4): the K = 4 products now run as MUL + RANK1 chains on the
  VXU over all pairs at once (bit-identical, after `linux-v17`).

On this board's 4 × 8 MXU and 16 VXU lanes the batched verify is not faster than per sequence (its benefit, the
descriptor count, matters at the product's latency); what the board shows is that the step's DeltaNet cost is
per-pair GEMM overhead the model did not have. Logs: `docs/results/fpga/v13/v13_mtp9*.log`, `v13_batchprof9.log`.

### GEMM epilogue at the step rate on the board (`socperf_v12`: v11 + step-rate write packer + next-block old-C prefetch, e41c414; 50 MHz, met, WNS +0.010 ns)

| Item | Result |
|---|---|
| Bare-metal regression (`KSPLIT=1 host/regress.sh`) | **all PASS** |
| W4A8 weight stream / `test_pv` | 59.3 / 62.7 B/cycle; P·V and QK within 0.2 % of v11 |
| Qwen3.5-0.8B, `numerics.sh` (10 runs) | token ids, step and acceptance counts **identical to v11** in every run |
| Decode NPU cycles per step | fp32 state −3.7 %, fp16 state −1.5 %, MTP −1.2 to −2.7 %; prefill −0.5 to −0.8 % |
| DeltaNet state update (per layer, 16 heads of 128 × 128) | fp32 110.7 k → **83.6 k** cycles (−24.5 %), fp16 92.0 k → **82.1 k** (−10.8 %): fp16 no longer saves anything, the update is now compute-bound rather than traffic-bound |
| Qwen3.5-9B, `numerics9.sh` (5 runs) | token ids and steps **identical to v10**; decode −1.3 % (fp32 state) / −0.7 % (fp16); DeltaNet layers 9.46 → **7.92 M** cycles per token (fp32), 8.65 → **7.82 M** (fp16) |
| FPGA resources | LUTs 766.7 k, registers 305.6 k (v11 767.1 k / 305.6 k) |

The performance model with this epilogue (unit-testbench calibrated, without the A / cross-batch prefetch that
socperf_v13 adds) gives 72.9 k cycles per layer for the update (−13 % against the board) and decode totals −1.4 % / −2.4 % (0.8B),
−3.0 % (9B; DeltaNet 7.21 M against 7.92 / 7.82 M) (`model/fpga_calib.py v12`). Logs: `docs/results/fpga/v12/`.

The multi-agent headline is dominated by speculative verify steps, so the board also profiled one
(`fpga/host/runs/mtpprof.sh`: MTP k = 3, the T = 4 verify graph, fp16 state + scores; `model/fpga_calib.py v12mtp`).
Qwen3.5-0.8B: 16.9 M cycles per verify step measured, 17.5 M modelled (+3.9 %): LM head 5.13 / 5.03 M, weight GEMMs
5.30 / 5.22 M, DeltaNet (chunked path, `dn.chunk` + `dn.recur` + conv / norms) 4.96 / 5.90 M (the model 19 %
conservative), attention 0.36 / 0.20 M, other VXU 1.12 / 1.18 M. Qwen3.5-9B: **134.3 M measured, 134.6 M modelled
(+0.2 %)**: weight GEMMs 88.3 / 88.1 M, LM head 27.3 / 24.5 M, DeltaNet 12.5 / 15.7 M (26 % conservative), attention
0.95 / 0.53 M, other VXU 5.2 / 5.7 M.

### Qwen3.5-9B with the INT4 KV cache on the board (`socperf_v12`, `fpga/host/runs/kv4_9.sh`, `npu-llm --kv int4`)

The KV cache in INT4 (q, k, v Hadamard-rotated per head; K with a scale per 32 of head_dim per token, V one scale per
token) on top of the production numerics (fp16 DeltaNet state and attention scores):

| Run (chat prompt, 25 tokens) | Tokens | Steps / accepted | Host emulation |
|---|---|---|---|
| greedy | `1860 63393 3992 3983 21054 279 …` (24) | 23 | **identical** |
| MTP k = 3 | identical to greedy | 9 / 14 of 27 drafts | **identical** |
| (INT8 KV, same numerics otherwise) | identical to the INT4-KV greedy, all 24 tokens | 23 | – |

At this short context the KV bytes are negligible, so the step costs what the rotations add: 123.9 M cycles per token
against 123.2 M with INT8 KV; the four rotation GEMMs per attention layer take 0.70 M cycles per token (0.6 %) and read
12.9 MB (the performance model's FP32-GEMM costing of them: 0.79 M, 12.3 MB). Quality (wikitext at 2k and 8k tokens,
GSM8K): `eval/reports/quality.md`. Log: `docs/results/fpga/v12/v12_kv4_9.log`.

At long context (`fpga/host/runs/longkv4.sh`: Qwen3.5-0.8B, the 21,000-token prompt of `longctx.sh`, 16 tokens):

| Run | Tokens | Decode, NPU cycles per token | Read per step |
|---|---|---|---|
| INT8 KV, V transposed (`--v-layout nk`) | `314 279 220 16 15 15 …`, identical to host emulation | 17.75 M (v10: 18.24 M) | 780 MB |
| INT4 KV (V K × N) | `19779 12434 61023 …`, identical to host emulation | 19.25 M | 819 MB |
| INT4 KV + fp16 state / scores | identical to the INT4-KV run | 19.06 M | 796 MB |

The INT4 cache is bit-exact on the board at 21k tokens too, but on this tile it is slower: its V cache is K × N
(npu-llm's INT4 path has no transposed layout), and with this tile's 32-column n-groups an INT4 V row is 16 bytes of
a 64-byte line, so P·V reads four times its bytes (`test_pv`: 15.6 B/cycle against 61.9 for INT8 N × K). The
performance model now charges a whole line for any narrower K × N V row (17.22 / 18.38 M cycles for the two decodes);
the headline design's 128-column n-groups make an INT4 V row exactly one line. (The prompt is random token ids, so
the generated text is degenerate in both; the INT4 cache changes the first argmax. Natural-text quality at 8k
tokens: `eval/reports/quality.md`.) Log: `docs/results/fpga/v12/v12_longkv4.log`.

### Long context with the V cache transposed (`socperf_v10`, `npu-llm --v-layout nk`, `fpga/host/runs/longnk.sh`)

On this tile a K × N V row of a 32-column n-group is half a line, and at 21k tokens a head's V no longer fits the L2,
so the K × N P·V streamed at the cold rate (~12 B/cycle, a third of the 21k decode step). With the V cache stored
N × K (each token's quantised row written as a column; bit-identical results, `docs/results/v_layout_nk.log`) the
rows are whole lines:

| Qwen3.5-0.8B, 21,000-token prompt, 16 tokens | V K × N (`v10_long_thp.log`) | V N × K (`v10_longnk.log`) |
|---|---|---|
| Tokens | `314 279 220 16 15 …` | identical |
| Decode, NPU cycles per token | 26.15 M | **18.24 M (−30 %)** |
| Prefill, NPU cycles | 158.6 G (3,174 s) | **94.2 G (1,887 s, −41 %)** |

Against the performance model set up as the board (`model/fpga_calib.py` with the measured weight-stream rate): 17.78 M
cycles per decode token at 21k (−2.5 %), 14.02 M at 40 tokens (measured 14.06 M, −0.3 %; fp16 state and scores
13.30 M vs 13.55 M, −1.8 %; before the DeltaNet recalibration below: 18.45 M, 14.65 M, 14.31 M). Two calibrations came from these runs: attention costs QK, the softmax and P·V one after another
(they are separate descriptors; one max() over the op had given 3.0 M cycles where the board takes ~4.2 M at 21k), and
the VXU runs at 0.95 x lane-ops / lanes on this 16-lane unit (softmax at 21k: 25.9 M lane-ops in 1.53 M cycles),
scaled up for wider engines by the dependent-uop spacing. The DeltaNet layers were 16-28 % conservative until the
per-descriptor profiles of the production-numerics runs (below) recalibrated three terms: the state GEMM runs at 1.2x
its MXU issue steps (39.1 k cycles per layer with either state precision; a small RTL unit test had suggested 2x), the
rank-1 update's old-C read and new-C write add to its compute instead of overlapping it (fp32 110.7 k, fp16 92.1 k
cycles per layer: the 18.6 k saved is the halved C traffic at the stream rate), and the layer's VXU ops (conv, norms,
gates) take 0.67 cycles per 16 lane-ops rather than the softmax's 0.95. `model/fpga_calib.py v10` now checks all five
profiled v10 runs (`docs/results/fpga/model_vs_fpga_v10.json`): totals −0.3 % to −2.9 %, DeltaNet −2 % to −6 %. The headline design is unaffected: its 128-column n-groups make every K × N V
row two full lines.

### Qwen3.5-9B on `socperf_v10` with the production numerics (`fpga/host/runs/numerics9.sh`)

| Run (chat prompt, 24 tokens) | Tokens | Steps / accepted | M cycles per step | GB read per step |
|---|---|---|---|---|
| greedy, fp32 state | `1860 63393 3992 3983 21054 279 …` | 23 | 125.2 (socperf_v3: 178) | 5.18 |
| greedy, fp16 state + fp16 scores | identical | 23 | 124.0 | 5.13 |
| MTP k = 3, fp16 state + scores | identical | 10 / 13 | 236.6 (98.6 per token) | 8.78 |

The performance model set up as the board (measured weight-stream rate, 44.7 B/cycle) gives 122.1 M / 120.5 M cycles
per token for the two greedy runs: **−2.6 % / −2.9 %**, with the weight GEMMs at 87.1 M measured against 87.1 M
modelled, the LM head 27.2 M against 24.2 M and the DeltaNet layers 9.5 M / 8.7 M against 9.3 M / 8.1 M (10.6 M before
the DeltaNet recalibration). The 9B's weights
stream at 40–46 B/cycle where the 0.8B's run at 53–59 (the same LM-head format: 42 against 58.6 B/cycle): the 7.6 GB
model image reaches past this board's HBM into its DDR4, a property of the board's memory map and not of the NPU.
Logs: `docs/results/fpga/v10/v10_numerics9.log`.

### npu-llm's newer kernels on the board (`socperf_v10`, `linux-v12.elf`, `fpga/host/runs/numerics.sh`)

Speculative verify grouped per KV head with the fused causal softmax + P' quantiser (`NPU_V_SOFTMAX_PQ2_CAUSAL`), the
DeltaNet gates as one VXU row per token (`NPU_V_GDN_GATE_ROWS` + identity-GEMM transpose), and the Gated-DeltaNet
state in fp16 (fp16 GEMM B operand and accumulate) run on the RTL for the first time. Qwen3.5-0.8B, chat prompt,
32 tokens; host emulation of the same commands in brackets (`docs/results/attn_scores_f16.log`):

| Run | Tokens | Steps / accepted | Host emulation |
|---|---|---|---|
| greedy, fp32 state | `1860 63393 3992 … 628 381 6103` | 31 | identical |
| MTP k = 3, fp32 state | identical to greedy | 16 / 15 | identical |
| greedy, fp16 state | diverges from fp32 at token 29 | 31 | identical |
| MTP k = 3, fp16 state | its own sequence (verify keeps the state fp32 within a chunk) | 17 / 14 | identical |
| n-gram k = 3, fp16 state | identical to fp16 greedy | 28 / 3 | identical |
| greedy, fp16 state + fp16 scores | diverges from fp16-state greedy at token 22 | 31 | identical |
| MTP k = 3, fp16 state + fp16 scores | identical to fp16-state greedy | 17 / 16 | identical |

The board reproduces the functional model bit for bit, step and acceptance counts included. Per-descriptor decode
profiles (16 greedy tokens, short context):

| | M cycles / token | DeltaNet recurrence | DeltaNet gates |
|---|---|---|---|
| fp32 state | 14.06 | 2.73 M cycles, 43.3 MB | 0.041 M cycles (per-head gates on v9: 0.140 M) |
| fp16 state | **13.54 (−3.7 %)** | 2.39 M cycles, 24.4 MB | 0.041 M |
| fp16 state + fp16 scores | 13.55 | 2.39 M | 0.041 M (scores matter at long context) |

Logs: `docs/results/fpga/v10/v10_numerics.log`.

### Decode on `socperf_v3`: 2 MB pages and a per-op NPU profile

`npu-llm` now reports the NPU performance counters per decode (busy cycles, bytes, TLB-miss cycles), and with
`NL_HWPROF` it runs every graph one descriptor per `npu.exec` and records them per descriptor
(`fpga/host/runs/chat.sh` adds a profiled 16-token run; `fpga/host/prof_analyze.py` groups it by op). All 20 runs
below produce token ids identical to host emulation, MTP step counts included (`docs/results/fpga/v3_models/`).

**2 MB pages.** The model images' ext4 extents were not 2 MB-aligned (`mke2fs -d` ignores the stripe hints), so DAX
mapped the weights with 4 KB pages and the NPU walked a page table entry every 4 KB of weights; while one client
waits on a walk the DMA issues nothing. `fpga/host/mkmodels.sh` now builds the images with bigalloc (2 MB clusters):

| Model (q4, greedy) | 4 KB pages: M busy cycles / token (TLB-miss cycles) | 2 MB pages | Change | MB read / token | B / cycle | tok/s at 1 GHz (same cycles) |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 26.82 (8.9 %) | 25.51 (0.3 %) | −4.9 % | 624 | 24.4 | 39.2 |
| Qwen3.5-2B | 54.64 (19.0 %) | 50.62 (0.3 %) | −7.4 % | 1,400 | 27.6 | 19.8 |
| Qwen3.5-4B | 127.99 (20.7 %) | 118.30 (0.2 %) | −7.6 % | 2,955 | 25.0 | 8.5 |
| Qwen3.5-9B | 206.76 (31.7 %) | 178.33 (0.2 %) | −13.8 % | 5,178 | 29.0 | 5.6 |

(The miss counter counts cycles a request waited, so it overstates the loss where walks overlapped other work.)

**Where a decode step goes** (share of NPU busy cycles, 2 MB pages):

| Model | LM head | MLP | DeltaNet proj. | Attention proj. | DeltaNet recurrence | VXU ops | Weight GEMM stream |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 32.3 % | 18.1 % | 12.7 % | 2.9 % | **29.0 %** | 4.7 % | 32.8 B/cycle |
| Qwen3.5-2B | 35.3 % | 30.9 % | 13.1 % | 3.0 % | 14.7 % | 2.8 % | 32.4 B/cycle |
| Qwen3.5-4B | 19.5 % | 36.0 % | 16.6 % | 4.7 % | 20.5 % | 2.5 % | 30.9 B/cycle |
| Qwen3.5-9B | 20.9 % | 44.2 % | 15.0 % | 4.2 % | 13.6 % | 2.0 % | 34.4 B/cycle |

- Every weight GEMM streams at 31–35 B/cycle, the cold-stream limit of this build (the DMA request queue; fixed in
  `socperf_v4`). The LM head (vocabulary 248,320, Q8) is 570–1,140 MB per token.
- The DeltaNet recurrence (MXU mapping) moves little data but takes 7.4 M (0.8B, 2B) and 24.3 M (4B, 9B) cycles per
  token: per layer the state GEMM `[k;q]·S` (M = 2) takes ~105k cycles and the rank-1 update `S += k δᵀ` (K = 1,
  accumulate) ~310k, i.e. ~38 cycles per 32-column output row, one memory latency: the GEMM epilogue reads the old C
  row only one row ahead. The performance model assumed 16 columns per cycle for it (calibrated in RTL simulation
  with a near-zero memory latency).

### Decode on `socperf_v4` (32-entry DMA request queues)

The same runs as on v3 (2 MB pages, `linux-prof.elf`), all 12 token-identical to host emulation, MTP step counts
included (`docs/results/fpga/v4_models/`). M busy cycles per generated token:

| Model (q4) | Greedy v3 | Greedy v4 | Change | MTP k = 3 v3 | MTP k = 3 v4 | tok/s at 1 GHz (v4 greedy / MTP) |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 25.51 | 18.73 | −26.6 % | 35.42 | 26.90 | 53.4 / 37.2 |
| Qwen3.5-2B | 50.62 | 36.49 | −27.9 % | 53.76 | 40.27 | 27.4 / 24.8 |
| Qwen3.5-4B | 118.30 | 82.92 | −29.9 % | 101.21 | 74.33 | 12.1 / 13.5 |
| Qwen3.5-9B | 178.33 | 145.28 | −18.5 % | 149.09 | 121.95 | 6.9 / 8.2 |

The weight GEMMs now stream at 49–51 B/cycle (v3: 31–35), the 9B model's at 43: its 7.6 GB image runs past the
first 4 GB of the pmem region, which is HBM, into the DDR4 part. The DeltaNet recurrence gains only 12–15 % (its
state GEMM's 128-byte KN requests were the queue-bound part; the rank-1 update is the epilogue `socperf_v5` fixes).

The model, given only this build's measured weight stream (`model/fpga_calib.py v4`,
`docs/results/fpga/model_vs_fpga_v4.json`), M cycles per token, measured / model:

| Model | Total | LM head | Weight GEMMs | DeltaNet | Attention | Other VXU | Weight stream (B/cycle) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2b | 36.6 / 36.6 (+0.1 %) | 12.8 / 11.2 | 16.0 / 16.0 | 7.1 / 8.7 | 0.1 / 0.1 | 0.5 / 0.7 | 48.4 |
| Qwen3.5-4b | 83.0 / 79.2 (-4.6 %) | 15.9 / 13.7 | 42.7 / 40.8 | 23.2 / 23.1 | 0.3 / 0.2 | 0.9 / 1.4 | 49.2 |
| Qwen3.5-9b | 145.4 / 141.8 (-2.4 %) | 29.1 / 25.3 | 91.3 / 91.2 | 23.4 / 23.1 | 0.3 / 0.2 | 1.3 / 2.0 | 42.7 |

### Decode on `socperf_v5` (old-C ring epilogue)

The same runs as on v4 (`docs/results/fpga/v5_models/`, `v5_batch/`), all token-identical to host emulation, MTP step
counts included. M busy cycles per generated token:

| Model (q4) | Greedy v4 | Greedy v5 | Change | MTP k = 3 v4 → v5 | DeltaNet recurrence v4 → v5 | tok/s at 1 GHz (v5 greedy / MTP) |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 18.73 | 15.20 | −18.8 % | 26.90 → 23.38 | 6.31 → 2.79 (−56 %) | 65.8 / 42.8 |
| Qwen3.5-2B | 36.49 | 32.96 | −9.7 % | 40.27 → 37.28 | 6.32 → 2.79 (−56 %) | 30.3 / 26.8 |
| Qwen3.5-4B | 82.92 | 69.25 | −16.5 % | 74.33 → 66.43 | 21.35 → 7.72 (−64 %) | 14.4 / 15.1 |
| Qwen3.5-9B | 145.28 | 131.62 | −9.4 % | 121.95 → 114.16 | 21.34 → 7.72 (−64 %) | 7.6 / 8.8 |

Batched decode (B sequences, 16 tokens each; all token-identical):

| Model | B | v4 M cycles / step | v5 M cycles / step | Aggregate tok/s at 1 GHz v4 → v5 | Model, v5 (M cycles) |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 4 | 52.2 | 28.7 | 76.6 → 139.3 | – |
| Qwen3.5-0.8B | 16 | 188.2 | 95.8 | 85.0 → **167.0 (+96 %)** | – |
| Qwen3.5-2B | 4 | 70.8 | 47.2 | 56.5 → 84.7 | 48.8 |
| Qwen3.5-2B | 16 | 228.5 | 135.6 | 70.0 → **118.0 (+69 %)** | 126.7 (−6.6 %) |

Gemma-4-12B (dense, no recurrent state; 6 sequences at most in npu-llm): B = 1 155.7 M cycles / step, **B = 4
172.8 M (aggregate 6.4 → 23.1 tok/s at 1 GHz, 3.60×)**, tokens identical to host emulation, model 150.3 / 163.7 M
(`v5_batch/batch_g12.log`): with only a KV cache per sequence, batching a dense model is nearly free. At **B = 16**
(npu-llm now shares Gemma's scalar P-registers beyond 6 sequences too; `--ctx 256`: 16 × 4,096-token caches did not
fit the 4 GB of RAM) a step takes 391.7 M cycles, **40.9 tok/s aggregate (6.4×)**, tokens identical to host emulation
and to B = 4 per prompt (`v5_batch/batch16_g12.log`). It reads 16.0 GB per step against 7.7 GB at B = 1: the GEMM
engine keeps mres × mt = 8 rows of A resident and streams the weights once per such block, so 16 rows stream them
twice. The model had charged re-streaming by scratchpad capacity (one pass, 311.6 M cycles, −20 %); it now charges one
pass per block of mres × mt rows (363.1 M, −7.3 %; every measured batch, Qwen and Gemma, B = 1–16, within ±7.3 %).
For the design study this is a real cost: multi-agent steps of 16 sequences × (k + 1) draft rows exceed 32 resident
rows, so the multi-agent picks move to 32-row MXUs and their $/Mtok rises 13–39 %.

The model predicted the 2B B = 16 step at 127 M cycles before the build; the board measures 136 M. Against the
single-sequence profiles (`model/fpga_calib.py v5`, `docs/results/fpga/model_vs_fpga_v5.json`), M cycles per token,
measured / model:

| Model | Total | LM head | Weight GEMMs | DeltaNet | Attention | Other VXU |
|---|---|---|---|---|---|---|
| Qwen3.5-2b | 33.0 / 32.7 (-0.7 %) | 12.8 / 11.1 | 15.9 / 15.9 | 3.6 / 4.9 | 0.1 / 0.1 | 0.5 / 0.7 |
| Qwen3.5-4b | 69.3 / 68.9 (-0.5 %) | 15.9 / 13.7 | 42.6 / 40.7 | 9.5 / 13.0 | 0.3 / 0.2 | 0.9 / 1.4 |
| Qwen3.5-9b | 131.7 / 131.6 (-0.1 %) | 29.1 / 25.3 | 91.2 / 91.2 | 9.8 / 13.0 | 0.3 / 0.2 | 1.3 / 2.0 |

Totals within 0.7 %; the per-category residuals partly cancel (DeltaNet modelled ~30 % high, the Q8 LM head ~13 %
low: it streams at 45 B/cycle against the others' 49–51).

### Batched decode across the range on `socperf_v5`

Every sequence of every run token-identical to host emulation (`docs/results/fpga/v5_batch/`; 16 tokens per
sequence, `--ctx 512` for 4B / 9B, `--ctx 256` for Gemma at B = 16; the model with the per-block weight re-stream):

| Model (q4) | B | M cycles / step | Aggregate tok/s at 1 GHz | vs B = 1 | Model (M cycles) |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 1 | 15.2 | 65.8 | 1.00× | – |
| Qwen3.5-0.8B | 4 | 28.7 | 139.3 | 2.12× | – |
| Qwen3.5-0.8B | 16 | 95.8 | 167.0 | 2.54× | – |
| Qwen3.5-2B | 1 | 33.0 | 30.3 | 1.00× | – |
| Qwen3.5-2B | 4 | 47.2 | 84.7 | 2.79× | – |
| Qwen3.5-2B | 16 | 135.6 | 118.0 | 3.89× | – |
| Qwen3.5-4B | 1 | 69.2 | 14.4 | 1.00× | 68.9 (-0.4 %) |
| Qwen3.5-4B | 4 | 106.4 | 37.6 | 2.60× | 110.8 (+4.1 %) |
| Qwen3.5-4B | 16 | 315.1 | 50.8 | 3.51× | 334.2 (+6.1 %) |
| Qwen3.5-9B | 1 | 131.6 | 7.6 | 1.00× | 131.6 (-0.0 %) |
| Qwen3.5-9B | 4 | 170.8 | 23.4 | 3.08× | 175.2 (+2.6 %) |
| Qwen3.5-9B | 16 | 452.5 | 35.4 | 4.65× | 467.9 (+3.4 %) |
| Gemma-4-12B | 1 | 155.7 | 6.4 | 1.00× | 150.3 (-3.5 %) |
| Gemma-4-12B | 4 | 172.8 | 23.1 | 3.60× | 163.7 (-5.3 %) |
| Gemma-4-12B | 16 | 391.7 | 40.9 | 6.36× | 311.6 (-20.4 %) |

The hybrid Qwen3.5 models add a DeltaNet state update per sequence; the dense Gemma adds only its KV cache, so it
batches best (6.4× at B = 16). At 16 rows the 8-row resident block of this tile streams the weights twice.

### Gemma-4-12B on `socperf_v4` (dense 12B, the top of the target range)

Gemma-4-12B-it (Google's QAT q4_0 checkpoint) as Q4 weights + Q8 LM head is 8.6 GB with its bf16 embedding table,
more than the 8 GB pmem region. `npu-llm-convert --embed head` stores no table: the engine gathers the token's row
of the tied Q8 LM head and dequantises it on the VXU, so the model is **7.24 GB** (11.9 B linear parameters); on host
emulation its 32 generated tokens equal those of the bf16-embedding model.

| Item | Result (`docs/results/fpga/v4_models/gemma12b.log`) |
|---|---|
| Output | **32/32 and 8/8 tokens identical to host emulation**: "On-device language models provide enhanced privacy and security by ensuring that sensitive user data remains on the local hardware rather than being transmitted to a cloud" |
| Decode | 156.0 M busy cycles per token (prefill 22 tokens 10.4 s at 50 MHz): **6.4 tok/s at 1 GHz** on one 64-byte port; 7.70 GB read per token at 49.4 B/cycle; 1,451 descriptors per step, one `npu.exec` |
| Model (`model/hw.py` as the board, 49.4 B/cycle) | 150.3 M cycles per token (−3.7 %), without any Gemma-specific fitting |
| Per-op profile (`profile_gemma12b.json`) | **96.6 % weight GEMMs at 50.9 B/cycle** (MLP gate/up 41.3 % at 53.9, down 19.8 % at 51.6, LM head 16.8 % at 44.7, attention projections 18.7 %); all VXU work 3.4 %; page walks 0.4 % |

A dense 12B decode step is the weight stream and nothing else: the next factors are memory bandwidth (ports,
LPDDR5X in the product) and the LM head's bytes (Q4 head: −0.5 GB per token).

### Batched decode on `socperf_v4` (the multi-agent operating point)

`fpga/host/runs/batch.sh`: B chat sequences (four prompts, cycled) decoded together, one `npu.exec` per step for all
of them, 16 tokens each. Qwen3.5 batches stopped at 7 sequences (8 P-registers per sequence); batched-static decode
now shares one register bank and LOADs each sequence's attention registers per layer from a table
(`docs/results/fpga/v4_batch/`, every run token-identical to host emulation):

| Model (q4) | B | M cycles / step | Aggregate tok/s at 1 GHz | Per sequence | vs B = 1 | MB read / step | Model (M cycles) | vs host |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 1 | 18.7 | 53.4 | 53.4 | 1.00× | 624 | — | identical |
| Qwen3.5-0.8B | 4 | 52.2 | 76.6 | 19.2 | 1.43× | 786 | — | identical |
| Qwen3.5-0.8B | 16 | 188.2 | 85.0 | 5.3 | 1.59× | 2,006 | — | identical |
| Qwen3.5-2B | 1 | 36.5 | 27.4 | 27.4 | 1.00× | 1,400 | 36.6 | identical |
| Qwen3.5-2B | 4 | 70.8 | 56.5 | 14.1 | 2.06× | 1,567 | 76.1 | identical |
| Qwen3.5-2B | 16 | 228.5 | 70.0 | 4.4 | 2.56× | 3,579 | 234.4 | identical |

The weights are read once per step for all sequences, but every sequence adds its own DeltaNet state update: in the
model of this build 183 of the 234 M cycles of a 2B step at B = 16 (78 %), the rank-1 updates through the row-serial
GEMM epilogue. With the old-C ring epilogue (`socperf_v5`) the model predicts 127 M cycles (126 tok/s aggregate at
1 GHz, +80 %). The model tracks the measured batches within 1–7 %.

### PyTorch on the FPGA SoC

Debian riscv64 (python3-torch 2.12.1) with the riscv64 `torch_npu` build runs from the pmem region: the ext4 image
(`fpga/host/mktorch.sh`) holds the Debian tree, `/models/run.sh` chroots into it (DAX mount, read-only, tmpfs `/tmp`),
and `fpga/host/torch/run_tests.sh` runs the tests. The kernel adds what CPython expects and an `rng-seed`
(`sw/linux/build_fpga.sh NpuFpgaPerfConfig torch`). At 50 MHz `import torch, torch_npu` takes 301 s.

| Test | Result (`socperf_v3`, `docs/results/fpga/torch_fpga_v3.log`, `torch_fpga_v3_e2e2.log`) |
|---|---|
| NPU matmul 128×256×96 (fp32) vs CPU | max \|err\| = 0, PASS |
| `bitexact.py`: 27 native kernels (fp32, bf16, W4A8: mm, linear, softmax, norms, activations, SDPA-GQA, embedding, cumsum ...) | **27/27 SHA-256 digests and descriptor counts identical to host emulation** (functional model) |
| `opdiff.py`: 24 single ops, element by element | 24/24 identical |
| torch_npu kernel unit tests (`tests/test_kernels.py`, on the NPU; `torch_fpga_v3_e2e2.log`) | **131/133 pass** (1,008 s); the two failures were host-only checks (the MAC counter counts the MXU's padded slots on hardware; descriptor records come from the functional model), both now hardware-aware |
| **Qwen3.5-0.8B W4A8 greedy generation, transformers 5.19 on device `npu`** | **8/8 tokens identical to host emulation and to the CPU W4A8 reference** (" of its ability to run on a single"); load 120 s, prefill + 8 tokens 1,831 s at 50 MHz; in the last step every op runs natively except 18 depthwise convolutions and 4 copies (CPU fallback); 24,445 descriptors, 14.3 GB read by the NPU |

Re-run on the current SoC (`socperf_v17`: two VXU engines, NPU_VF_ASYNC, the GEMM / VXU / DMA changes since v3; Linux 8 GB
with the polling `npurt::fence()`; `docs/results/fpga/v17/torch_fpga_v17.log`, 2026-11-04), against a fresh host-emulation
run of the same sources:

| Test | Result (`socperf_v17`) |
|---|---|
| NPU matmul 128×256×96 (fp32) vs CPU | max \|err\| = 0, PASS |
| `bitexact.py`: 27 native kernels | **27/27 digests and descriptor counts identical to host emulation** (and to the October arm64 host run) |
| `opdiff.py`: 24 single ops | **24/24 identical** |
| `tests/test_kernels.py` | 130 pass, 1 skipped; the two failures (`test_sum_mean_amax`, dim 0) were the test's op-name check: a sum / mean over a non-innermost dim now runs as a GEMM (`aten::bmm`); the test accepts either, 133/133 on the host |
| **Qwen3.5-0.8B W4A8 greedy generation, transformers 5.19 on device `npu`** | **8/8 tokens identical to host emulation and to the CPU W4A8 reference** (" of its ability to run on a single"); 4 small `copy_` fallbacks per step |
| kernel RCU stall warnings during long NPU jobs | none (the 9B board run on the blocking fence showed two) |

Getting there found three bugs that neither host emulation, QEMU, Spike nor bare-metal RTL simulation could show:

1. **`npu.fence` did not wait** (software). A RoCC instruction does not stall Rocket: the hart waits for `rd` only
   when a later instruction reads it. `Cmd::submit` kept the fence status for later, so it freed scratch buffers and
   constant blocks while the NPU still read them, and the caller read results before the last lines were written.
   The first run gave 21/27 digests: e.g. `x.abs() + 1` was right up to a timing-dependent element (2,048-2,816 of
   3,584) and `abs(x)` after it (the constant block, freed and reused, read as zero). Descriptor tracing or any slow
   CPU work after the fence hid it; bare-metal tests hide it because they use the status right away.
   `npu_fence()` now reads `rd` at once and fences (`sw/libnpu/npu_rocc.h`), as does the kernel's `switch_mm` drain.
2. **NPU translations survived `munmap`** (kernel). The NPU TLB and the DMA's per-client page cache were flushed only
   on `switch_mm`; every kernel TLB flush now flushes them on the harts in the mask (`sw/linux/apply_xnpu.py`).
3. **VXU resident programs survived an address-space switch** (RTL). Programs are cached by virtual address and were
   never invalidated, so a process could run another process's program at a reused address; `npu.cfg TLB_FLUSH` now
   also drops them (in `socperf_v4`).
4. **The lowering emitted descriptors the RTL rejects** (software + functional model). Qwen3.5-0.8B W4A8 generation
   stopped in its first `aten::copy_` with `NPU_ERR_ENGINE` (`docs/results/fpga/torch_fpga_v3_e2e.log`). The VXU
   streams a row at column stride 1 or broadcasts one element (0); the kernel lowering put any innermost stride
   there (transposing copies, reductions and softmax over a non-last dim, transposed matmul operands), and the
   functional model executed them, so host emulation passed. The functional model now rejects exactly what
   `VxuEngine` / `GemmEngine` reject (also GEMM K = 0 and K × elemsize(A) above the A row), and the lowering
   avoids them: elementwise ops move another dim to the columns (or run one element per row), row ops stage those
   operands through contiguous scratch, GEMMs longer than the A row (16 KiB) are split along K into whole scale
   blocks (fp32 accumulation), K = 0 is a fill. With the old lowering 20 of torch_npu's 134 tests fail on the
   strict model; with the new one 135/135 (plus a K-split test) pass and host W4A8 generation is unchanged.
   On the board the end-to-end generation then runs through, token-identical (table above).

Tools: `sw/libnpu/bmtest/kern_test` (torch_npu's kernel sequences with output digests, for host emulation, bare metal
and Linux), `NPU_TRACE_DESCS=1` (descriptor trace from libnpu), `fpga/host/torch/{opdiff,readback,history}.py`.
