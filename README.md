<p align="center"><img src="docs/static/img/elberta.svg" width="96" alt="Elberta logo: a peach with a routed stem"></p>
<h1 align="center">Elberta</h1>
<p align="center">An open RISC-V SoC for low-cost local AI agents.</p>

A Linux-capable RISC-V SoC with a unified-memory AI accelerator (the NPU), designed to minimise
**cost and energy per generated token** for 1–12 B-parameter language models, especially
agentic ones, running locally on consumer devices.

**[Project page](https://broyojo.com/elberta/) · [Technical report (PDF)](docs/static/elberta.pdf)**
· David Andrews, Cheng-Jhih Shih, Yingyan (Celine) Lin, Georgia Institute of Technology

* **CPU:** RISC-V RV64GC (Rocket in the RTL prototype), Sv39, running Linux 6.12.
* **NPU:** attached through **Xnpu**, a custom-0 instruction set extension. It executes 128-byte
  operator descriptors that live in ordinary virtual memory.
  * Block-scaled INT8×INT4 / INT8 GEMM with fused FP32 accumulation (Q4_0 / QAT-compatible), plus
    FP32/BF16/F16 GEMM.
  * A microprogrammed FP32 vector unit with a 55-program library (softmax, norms, RoPE, Q8
    quantiser, transcendentals at 0.5–6 ulp) plus 26 fused programs for the LLM engine (incl. Q4
    quantisers), and a hardware EXP2 uop (≤ 1.04 ulp).
  * Gather/copy engines and P-register command-buffer replay.
* **Unified memory:** the NPU translates the issuing process's virtual addresses through the
  CPU's page tables and is coherent through the shared L2. A PyTorch tensor's pointer is directly
  an NPU operand.
* **PyTorch:** an `npu` device with about 70 native kernels and a zero-copy CPU fallback; every
  tested OpInfo entry passes (678 in fp32, 552 in bf16, sparse layouts included). It also runs on our own Linux kernel with the NPU behind the MMU (Spike full
  system, PyTorch 2.12): 27/27 NPU kernel outputs are bit-identical to host emulation, and
  Qwen3.5-0.8B (W4A8) generates the same tokens as on the host.
* **Native engine:** `npu-llm`, a C++ inference engine using command-buffer replay and MTP
  speculative decoding, with an INT8 or INT4 (Hadamard-rotated) KV cache. Batches of any size decode with MTP
  in three NPU executions per round: one verify graph for every sequence's k + 1 rows (the DeltaNet layers in a
  fixed number of descriptors for any batch, the state read once and updated once after acceptance), one fix-up
  and one draft graph for all sequences.

## Repository map

| path | what |
|---|---|
| `npu/include/npu_isa.h` | **The ISA**: canonical definition of instructions, descriptors and micro-ops |
| `npu/func/` | Bit-accurate functional model (C++), the golden reference |
| `npu/rtl/src/main/scala/npu/core` | Chisel engines: GEMM/MXU, VXU, copy, DMA ports, FP helpers |
| `npu/rtl/src/main/scala/npu/soc` | RoCC frontend, DMA with TLB, Chipyard integration |
| `npu/rtl/chipyard` | SoC configs (`NpuRocketConfig`, `NpuPerfConfig`, `NpuLinuxConfig`) |
| `npu/rtl/unit` | Standalone engine testbench (Verilator, DMA model) and vector generator |
| `npu/hls/mxu_lane` | Catapult HLS implementation of the MXU lane (PPA cross-check) |
| `npu/syn` | Design Compiler and power flows, TSMC 28HPC+ SRAM characterisation |
| `sw/ucode` | VXU microcode assembler and program library |
| `sw/pynpu` | Python bindings, descriptor builders, functional and accuracy tests |
| `sw/libnpu` | Runtime: RoCC wrappers, host emulation, kernel library |
| `sw/torch_npu` | PyTorch `npu` backend |
| `sw/npu_llm` | Native LLM inference engine (Qwen3.5 / Gemma 4) |
| `sw/baremetal`, `sw/linux` | SoC tests; kernel patch, config, image builds, user-space NPU apps |
| `sw/spike`, `sw/qemu` | ISS extensions: Spike (full-system Linux) and QEMU linux-user (riscv64 PyTorch) |
| `model/` | Workload, performance, energy and cost model; DSE; comparisons; plots |
| `eval/` | Model quality under NPU numerics; speculative-decoding acceptance |
| `docs/` | Architecture, the [Xnpu instruction set reference](docs/isa.md), verification, cost model, HLS study, research inputs, results |

## Headline results so far

These are updated as work completes; `docs/` has the details.

* **Bit-exact RTL:**
  * GEMM / MXU engine: 22 cases plus 6 DeltaNet-state-update / accumulate cases on up to 5 MXU configurations
    (INT4 B in both layouts, per-batch α/β, resident rows mres 2–8), under DMA latency, bandwidth and stall stress,
    plus directed and performance cases.
  * VXU: 219 cases at 8, 16 and 64 lanes (the EXP2 uop, packed INT4 stores, the npu-llm programs), under
    DMA latency, bandwidth and stall stress.
  * Full SoC: W4A8 GEMV/GEMM, and a whole transformer MLP block as a single `npu.exec`
    (6 descriptors).
* **Bandwidth:** on the product NPU tile at an LPDDR5X-like ~112-cycle latency, a cold W4A8 weight stream
  sustains 61.4 B/cycle through one 64-byte port (96 %), and attention reads the KV cache at 59–62 B/cycle
  (`docs/results/rtl_pv_dma.log`). In unit tests the MXU reaches 71–81 % utilisation on prefill GEMMs.
* **Operating system:** Linux 6.12 boots on the RTL SoC (Rocket + NPU, Verilator) and on Spike.
  On both, user-space programs run GEMV/GEMM, a whole MLP block and VEC on the NPU through
  virtual memory, bit-exact. On the RTL, `init done` comes at 453M simulated cycles
  (`docs/results/linux_rtl_boot.log`). SMP Linux on a dual-core Rocket SoC brings up both harts
  and passes the same tests (`docs/results/linux_rtl_smp_boot.log`). The native LLM engine runs a tiny
  Qwen3.5-architecture model on the RTL SoC with the same tokens as host emulation
  (`docs/results/rtl_npu_llm_tiny.log`).
* **FPGA prototype (VCU128, the product NPU tile at 50 MHz, 8 GB HBM + 4 GB DDR4):** Linux 6.12 with `npu-llm`
  running Qwen3.5-0.8B and -9B: every run (greedy, MTP and n-gram speculation, fp32 / fp16 state, INT8 / INT4 KV,
  21k-token context) token-identical to host emulation, on every bitstream (`socperf_v3` … `socperf_v12`); per-op NPU
  profiles calibrate the performance model (9B speculative-verify step: 134.3 M cycles measured, 134.6 M modelled)
  (`docs/fpga.md`).
* **Whole-SoC place and route (Fusion Compiler + PrimeTime, 28 nm, 1 GHz target):** 4.47 mm² of cells incl. 268 SRAM
  macros, NPU-active power 0.21 W from gate-level SAIF, gate-level simulation of the netlist passing the regression
  and the tiny LLM; timing within 0.15 ns at reg→reg (v11; every remaining path in the VXU, which the v12 run
  registers) (`docs/results/pnr/`, `docs/verification.md`).
* **Silicon (TSMC 28HPC+ and N7):**
  * GEMM engine with explicitly pipelined FMAs meets 1 GHz in a single-pass, clock-gated compile
    (265k µm² at 8 lanes, 0.27 pJ marginal per MAC).
  * DC with switching activity from RTL simulation, at 1 GHz: GEMM engine 16.0k µm² per lane
    (FP32 block accumulation included); VXU 11.1k µm² per lane and 3.7 pJ per lane-op,
    clock-gated.
  * Fusion Compiler + PrimeTime place and route of the MXU slice: timing met at 1 GHz, cells
    +4.9 %, power +11 % over synthesis.
  * The same RTL with N7 cells: 0.14× the area and 0.39× the energy of 28 nm.
* **Design-space study:** up to 200,000 design and operating points per model (node, MXU, VXU,
  scratchpad, 64–512-bit LPDDR5X, batch, draft length) under a 25 W budget, with the performance model
  calibrated on the RTL and the FPGA board (Qwen3.5-0.8B and 9B decode within 0.3–3 % of the board's measured cycles per
  token, the 0.8B at 40 and 21k tokens of context; per-descriptor profiles for every op category). The
  headline SoC is the cheapest multi-agent design for Qwen3.5-9B within a 25 W peak budget: N4 at 1.7 GHz, three NPU
  tiles (one per LPDDR5X DMA port), each with a 16×32×32 MXU and a 2 MB scratchpad (128 token rows resident, so a
  32-agent verify step of 4 rows each streams every weight once), four 64-lane VXU engines per tile (768 lanes) and
  12 GB of 256-bit LPDDR5X-9600, with a $334 BOM (50 mm² die; $180 of it is DRAM, $90 amortised N4 NRE):

  | Qwen3.5-9B on the headline SoC | throughput | cost | energy |
  |---|---|---|---|
  | one agent (MTP, 5 drafts) | 139 tok/s | $0.056 per million tokens | 0.094 J/token |
  | 32 concurrent agents (MTP, 3 drafts) | 32 × 44 = 1406 tok/s | $0.0055 per million tokens | 0.0098 J/token |
  | one agentic task (6k-token cached prompt, 15 turns of 800 tokens in / 250 out) | 35 s | $0.00027 | 450 J |
  | M4 Mac mini, measured (mlx-lm; 1 / 32 agents) | 21 / 32 × 4.9 tok/s | $0.66 / $0.091 per million tokens | 1.15 / 0.21 J/token |
  | RTX 4090 PC, measured (vLLM; 1 / 32 agents) | 213 / 32 × 87 tok/s | $0.28 / $0.024 per million tokens | 0.93 / 0.12 J/token |

  The two measured devices (`model/bench`) use launch prices ($599; $1,599 GPU + $700 PC) and measured power plus
  15 W. With our BOM marked up 1.5× and 32 agents on each device, the chip gives every agent 9× the M4's speed at 11×
  lower cost per token, and costs 3× less per token than the RTX 4090 PC. For one agent the cheapest estimated
  commercial device (Jetson Orin Nano Super) costs about 6× more per token. The cheapest single-agent design above 60 tok/s is N12 with
  one 16×16×32 tile per port on 256-bit LPDDR5X: 135 tok/s at $0.046 per million tokens (N6 on 384-bit: 186 tok/s at $0.048).
  These figures include a correction of October 28: host-emulation profiles of a 32-agent verify step showed the
  Gated-DeltaNet layers' VXU ops requesting 18 GB per step (the chunk's per-pair products as VXU chains that
  stream every (sequence, head) pair per step), which the model had charged as lane-ops only. `npu-llm` now runs
  the chunk as two batched GEMMs (4.6 GB), and the model charges the measured traffic: the headline went from
  $0.0048 at 50 tok/s per agent to $0.0060 at 40; the one-pass short conv (VXU loads at row offsets) and the lazy
  state update brought it to $0.0057 at 43, and the GEMM engine skipping empty column groups (the chunk's dot
  products over 4 pairs per batch entry) to $0.0055 at 44; a second correction (the chunk's small per-pair factors
  cost per row whatever the lanes, about 12 ms of the step at 1,024 pairs, again uncharged) took it to $0.0060 at 40,
  and computing them by recurrence and a forward sweep to $0.0058 at 41 with 3 drafts and a 2 MB scratchpad.  A third
  correction (November 1): the 1024 lanes behind those figures could not be built, an engine holding at most 64, and one engine
  per tile would have been $0.0073 at 32; the NPU now runs row-local VEC ops across several engines per tile (3.31× on four
  engines in SoC RTL, same tokens; 5.8 % off Qwen3.5-9B steps with two on the FPGA board), which holds $0.0058 at 41 on a
  49 mm² die instead of 46; fewer VXU passes over the DeltaNet rows (the conv's SiLU applied by its readers, q written
  straight into the chunk's operand: −9 % of their bytes, bit-identical) then took it to $0.00575 at 42, and charging
  the chunk's per-row factors over a tile's engines (they divide by batch, as npu-llm splits them) to $0.0056 at 44,
  and the k / q norms in one pass, both v-heads of a k-head from one descriptor, to $0.0055 at 44.  Agents of one
  application share their system prompt and tools: with a 6k-token prefix read once for all 32 (`npu-llm
  --shared-prefix`, equal to fp32 rounding) the same SoC models $0.0051 at 47 tok/s per agent
  (`docs/results/dn_chunk_gemm.log`, `vxu_ldoff.log`, `dn_lazy.log`, `gemm_gskip.log`, `vxu_engines.log`, `docs/cost_model.md` §6).  The FPGA board with this DeltaNet path measures batched-MTP steps of Qwen3.5-9B within
  5–7 % of the model at 4, 16 and 32 agents (`docs/fpga.md`, socperf_v14).
  The multi-agent step is bound by the Gated-DeltaNet state work as much as by the weights: every (sequence, head)
  state is its own small FP32 GEMM, which the RTL unit testbench measures at about twice its arithmetic (the state
  stream and pipeline fill do not overlap one pair's compute), so the model charges it that way and splits it over
  the NPU tiles; the board's batched-MTP profile confirmed the DeltaNet layers as the cost the earlier model missed.
  The 9B's KV cache is INT4 (`npu-llm --kv int4`: q, k, v Hadamard-rotated per head, K with a scale per 32 of
  head_dim, V one scale per token), which lets 32 agents share the 12 GB: wikitext perplexity on the production
  weights 8.190 against 8.198 with INT8 KV at 2k tokens and 7.992 against 8.003 (fp32) at 8k, GSM8K 94/100 as with
  INT8, and on the FPGA board tokens identical to host emulation and to the INT8-KV run; with INT8 KV the pick was
  24 agents at $0.0060 per million tokens (before the October 28 correction, against $0.0048 with INT4).
  The design space ties the GEMM engine's resident rows to the scratchpad (its A buffer is mres × mt rows of
  16 KB; RTL unit tests bit-exact at mres 2, 4 and 8): before, a larger scratchpad cost area without buying rows,
  and the pick was an N4 32×32×64 / 1 MB design at 16 × 66 tok/s and $0.0073 per million tokens.
  The model costs attention as `npu-llm` issues it (K and V re-streamed per block of resident GEMM rows, the
  scores through memory; found by profiling prefill on the FPGA board), with speculative-verify attention
  grouped per KV head, the Gated-DeltaNet state and the attention scores stored in fp16 (9B: KL 0.0005 against
  fp32 state; 0.8B with both: unchanged against the HF reference; fp32 state cost $0.0050 per million tokens against $0.0048 before the October 28 correction).
  The GEMM epilogue streams the DeltaNet state update at its step rate with the next block's old state and A rows
  read during the current block, across batches too (RTL unit tests: the 8-head rank-4 update 2.55× faster at a
  150-cycle memory latency; FPGA board with the first half of it: the 9B's DeltaNet layers −16 %).
  The DeltaNet gates run as one lane-parallel VXU row per token (they were one latency-bound row per head).
  The engine deploys the evaluation's GPTQ Q4 weights and, for the 9B, a GPTQ Q4 LM head. Over 2.2k
  long-context decode positions that gives 87.6 % top-1 against fp32 and perplexity +6.0 %. The earlier
  round-to-nearest weights with a Q8 head gave 84.9 % and +10.2 %.
  Full tables and every model are in `docs/report/index.html`
  ([online](https://broyojo.com/elberta/report/)).

## Reproducing

Builds run on a Linux server with Chipyard 1.14, Verilator, VCS/DC/Catapult (for the
proprietary steps) and the TSMC 28HPC+ libraries. `scripts/` contains the helpers used here:

| script | purpose |
|---|---|
| `sync` | push the repository to the server |
| `eic` / `cy` | run a command on the server, optionally inside the Chipyard environment |
| `npu_build CONFIG` | build a Chipyard simulator with the NPU |
| `npu_run CONFIG test.riscv` | run a bare-metal test |

Engine unit tests: `cd npu/rtl/unit && make ENGINE=gemm|vxu|copy test`.
Functional model and ISA tests: `make -C npu/func && cd sw/pynpu && pytest tests`.

## License

Apache License 2.0; see [LICENSE](LICENSE). Building the chip needs the Synopsys tools and the TSMC libraries, which
are not part of this repository and come under their own licenses.
