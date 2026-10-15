# Edge LLM SoC

A Linux-capable RISC-V SoC with a unified-memory AI accelerator (the NPU), designed to minimise
**cost and energy per generated token** for 1–12 B-parameter language models, especially
agentic ones, on consumer edge devices.

* **CPU:** RISC-V RV64GC (Rocket in the RTL prototype), Sv39, running Linux 6.12.
* **NPU:** attached through **Xnpu**, a custom-0 instruction set extension. It executes 128-byte
  operator descriptors that live in ordinary virtual memory.
  * Block-scaled INT8×INT4 / INT8 GEMM with fused FP32 accumulation (Q4_0 / QAT-compatible), plus
    FP32/BF16/F16 GEMM.
  * A microprogrammed FP32 vector unit with a 55-program library: softmax, norms, RoPE, Q8
    quantiser, transcendentals at 0.5–6 ulp.
  * Gather/copy engines and P-register command-buffer replay.
* **Unified memory:** the NPU translates the issuing process's virtual addresses through the
  CPU's page tables and is coherent through the shared L2. A PyTorch tensor's pointer is directly
  an NPU operand.
* **PyTorch:** an `npu` device with about 70 native kernels and a zero-copy CPU fallback; 99.6 %
  of OpInfo ops pass.
* **Native engine:** `npu-llm`, a C++ inference engine using command-buffer replay and MTP
  speculative decoding.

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
| `docs/` | Architecture, verification, cost model, HLS study, research inputs, results |

## Headline results so far

These are updated as work completes; `docs/` has the details.

* **Bit-exact RTL:**
  * GEMM / MXU engine: 27 cases across 4 configurations.
  * VXU: 209 cases at 8–64 lanes, under DMA latency, bandwidth and stall stress.
  * Full SoC: W4A8 GEMV/GEMM, and a whole transformer MLP block as a single `npu.exec`
    (6 descriptors).
* **Bandwidth:** in the SoC, a decode-style weight stream sustains 91 % of the system-bus
  bandwidth. In unit tests the MXU reaches 71–81 % utilisation on prefill GEMMs.
* **Operating system:** Linux 6.12 boots on Spike with the NPU and runs NPU programs from user
  space through virtual memory. OpenSBI boots on the RTL SoC; the kernel boot is in progress.
* **Synthesis (TSMC 28HPC+, 1 GHz, DC with SAIF activity):** HLS MXU lane slice 7,633 µm²; GEMM
  engine 0.32 pJ per marginal MAC including FP32 block accumulation; VXU 11.1k µm² per lane and
  3.7 pJ per lane-op (clock-gated).
* **Design-space study:** up to 112,000 design and operating points per model (node, MXU, VXU,
  scratchpad, 64–512-bit LPDDR5X, batch, draft length) under a 25 W budget. The headline SoC is
  N12, a 32×32×64 MXU, 1,024 VXU lanes and 12 GB of 256-bit LPDDR5X-9600, with a $259 BOM:

  | Qwen3.5-9B on the headline SoC | throughput | cost | energy |
  |---|---|---|---|
  | one agent | 140 tok/s | $0.044 per million tokens | 0.086 J/token |
  | 16 concurrent agents | 16 × 65 = 1,040 tok/s | $0.0060 per million tokens | 0.014 J/token |
  | cheapest commercial device, same model and method | 7–44 tok/s | $0.48–2.8 per million tokens | – |

  Even with our BOM marked up 1.5× and speculative decoding off, one agent costs about 3× less
  per token than the cheapest commercial device. With multi-token prediction it is about 7× less.
  Full tables and every model are in `docs/report/index.html` (published privately at
  https://claude.ai/artifact/MYWDJeu6ztLqmgiD6Cv8PY).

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
