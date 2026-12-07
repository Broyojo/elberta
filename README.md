<p align="center"><img src="docs/static/img/elberta.svg" width="96" alt="Elberta logo: a peach with a routed stem"></p>
<h1 align="center">Elberta</h1>
<p align="center">An open RISC-V SoC for low-cost local AI agents.</p>
<p align="center">
  <a href="https://broyojo.com/elberta/"><b>Project page</b></a> ·
  <a href="docs/static/elberta.pdf"><b>Technical report (PDF)</b></a> ·
  <a href="docs/isa.md"><b>Instruction set</b></a>
</p>
<p align="center">David Andrews, Cheng-Jhih Shih, Yingyan (Celine) Lin · Georgia Institute of Technology</p>

Elberta is a Linux-capable RISC-V chip whose AI accelerator shares memory with the CPU, designed around one
number: what each token an AI agent generates costs on a local device.

* **Runs on real hardware.** On an FPGA, it boots Linux and runs Qwen3.5-9B token for token with the reference.
* **Laid out.** The 28 nm SoC is placed, routed and signed off.
* **The 4 nm design** runs 32 agents at 44 tok/s each on Qwen3.5-9B, for $0.0055 per million tokens:
  9× the speed per agent and 11× cheaper per token than an M4 Mac mini we measured with the same 32 agents.

## What's inside

* **CPU:** RISC-V RV64GC (Rocket), Sv39, running Linux 6.12.
* **NPU:** block-scaled INT8×INT4 matrix units, a microprogrammed FP32 vector unit and copy engines, driven by
  **Xnpu**, a custom-0 extension whose operator descriptors live in ordinary virtual memory.
* **Unified memory:** the NPU translates through the CPU's page tables and is coherent through the shared L2, so a
  PyTorch tensor's pointer is directly an NPU operand.
* **PyTorch:** an `npu` device with about 70 native kernels and a zero-copy CPU fallback.
* **`npu-llm`:** a native C++ inference engine with batched MTP speculative decoding and an INT8/INT4 KV cache.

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
| `docs/` | Architecture, the [Xnpu instruction set reference](docs/isa.md), verification, cost model, HLS study, research inputs, results ([running log](docs/results.md)) |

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

## Citation

```bibtex
@techreport{andrews2026elberta,
  title       = {Elberta: An Open {RISC-V} {SoC} for Low-Cost Local {AI} Agents},
  author      = {Andrews, David and Shih, Cheng-Jhih and Lin, Yingyan (Celine)},
  institution = {Georgia Institute of Technology},
  year        = {2026},
  url         = {https://broyojo.com/elberta/}
}
```

## License

Apache License 2.0; see [LICENSE](LICENSE). Building the chip needs the Synopsys tools and the TSMC libraries, which
are not part of this repository and come under their own licenses.
