# Edge-LLM SoC — Architecture Specification

Status: living document. Everything described here exists in this repository as RTL,
a functional model, or software. Each section points to the code.

## 1. Goals and design principles

The SoC is for consumer edge devices (an "agent box", laptop or SBC class) that run
open 1–12 B-parameter LLMs locally. The figure of merit is cost per generated token
(and per agentic task) along the latency–throughput Pareto frontier:

```
$/token = (capex / (lifetime · utilisation)) · t_token  +  E_token · $/J
```

Four observations from the analytic model (`model/`, see the DSE report) drive the design:

1. **Decode is memory-bandwidth bound.** For example, an 8–9 B model reads about 4.5 GB of weights per
   token at 4.5 bits/weight. Every weight byte costs about 40 pJ of LPDDR5X access energy, versus
   about 1 pJ of MAC energy. Bandwidth per dollar and bytes per token dominate both $/token and J/token.
2. **DRAM capacity dominates the BOM.** In late 2026 LPDDR5X costs about $15/GB, so 12–16 GB costs
   $180–240, against $5–40 for the SoC die. The optimum is the *minimum capacity that holds the
   model* on the *widest affordable bus*.
3. **Spare compute turns into effective bandwidth.** It powers speculative decoding (Qwen3.5 ships an
   MTP head; Gemma 4 ships drafters) and batching of concurrent agent threads: each weight fetch
   produces several tokens. The matrix unit therefore needs enough MACs to verify roughly 8–16
   tokens per weight fetch at full DRAM bandwidth, plus compute for prefill.
4. **Unified, coherent, virtually addressed memory removes copies.** The CPU, PyTorch and the NPU
   share tensors in place. Unsupported ops fall back to the CPU without copying, which gives full
   PyTorch coverage for free.

## 2. SoC overview

```
 ┌──────────────────────────── SoC (Chipyard / TileLink) ─────────────────────────────┐
 │  Rocket/BOOM RV64GC tiles (Linux, Sv39)                                             │
 │   ├─ L1 I/D, PTW ──────────────┐                                                     │
 │   └─ RoCC custom-0 ─► NPU ─────┤ (shares the hart's page-table walker)               │
 │                     ├ frontend: cmd queue, P-regs, descriptor fetch/dispatch         │
 │                     ├ DMA: TLB, byte-stream read/write clients, line re-alignment    │
 │                     ├ GEMM engine + MXU (mt×nt lanes, 32-wide INT dot + FP32 FMA)    │
 │                     ├ VXU: microprogrammed fp32 SIMD (vlanes)                         │
 │                     └ COPY/GATHER engine                                              │
 │  NPU DMA ──(dedicated tlNode master)──► system bus ─► inclusive L2 (banked) ─► mem   │
 │  CLINT, PLIC, UART, boot ROM, debug                    channels ─► LPDDR5X PHYs     │
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

* **CPU.** Rocket (in-order, RV64GC, Sv39) in the RTL prototype. The product configuration uses
  BOOM or another out-of-order RV64GCV cluster; the CPU only orchestrates (tokenisation, sampling,
  tool calls).
* **Unified memory.** The NPU masters the system bus through the tile's `tlNode`, so all of its
  traffic passes through the coherent inclusive L2. The NPU is fully coherent with CPU caches and
  needs no flushes. It uses the issuing process's virtual addresses: the NPU TLB (Rocket `TLB`
  class) walks the hart's page tables through the RoCC PTW port.
* **Linux.** Kernel 6.12 with a small patch, `sw/linux/apply_xnpu.py`:
  * user tasks run with `sstatus.XS ≠ 0`, so the custom instructions are legal in U-mode;
  * `switch_mm` drains the NPU (`npu.fence`) and flushes its TLB, so queued work never runs under
    another address space.

  The boot flow is OpenSBI `fw_payload` with the SoC's own device tree (`sw/linux/build.sh`).

## 3. Instruction set: Xnpu (`npu/include/npu_isa.h`)

This section summarises the instruction set. [`isa.md`](isa.md) is the complete reference.

Instructions are RISC-V custom-0, RoCC R-type:

| funct7 | instr | operands | semantics |
|---|---|---|---|
| 0 | `npu.exec` | rs1 = VA of descriptors, rs2 = count | enqueue N 128-byte descriptors (async) |
| 1 | `npu.setr` | rs1 = value, rs2 = P-reg | ordered P-register write |
| 2 | `npu.getr` | rd ← P[rs1] | after earlier work completes |
| 3 | `npu.fence` | rd ← error status | wait for completion |
| 4 | `npu.status` | rd | non-blocking busy/outstanding |
| 5 | `npu.cfg` | rs1 = value, rs2 = key | perf reset, NPU TLB flush |
| 6 | `npu.perf` | rd ← counter[rs1] | busy cycles, bytes, MACs, lane-ops, descriptors, TLB misses; index 15: capability word (A-buffer size, MXU tile, vector lanes, K-split support) |

**Long reductions.** The GEMM engine holds one A row of at most `abufBytes` (16 KB in the product tile).
The sequencer splits a GEMM whose row is longer into K chunks of one A buffer each. Each chunk drains
before the next one reads C. The first chunk applies β, its vector and the bias; later chunks accumulate
onto C (ACCUM, β = 1). K is therefore bounded only by its 32-bit slot, also when it comes from a P-register.
That matters for attention, whose P·V reduction runs over the KV length set at run time. One descriptor of
it used to cap the context at 16 K tokens with an int8 KV cache and 4 K with fp32. The functional model
splits identically. Software reads the A-buffer size and this capability from `npu.perf` index 15
(`NPU_PERF_CAPS`). On NPUs without it, libnpu and npu-llm split statically sized reductions themselves.

Rocket also stalls a `fence` instruction while the NPU is busy (`io.busy`), so ordinary RISC-V
fences order CPU and NPU memory accesses.

**Descriptors** are 32 × 32-bit slots in ordinary memory. Any slot can be marked *indirect*, in
which case its value comes from a P-register at execution time; address slots take all 64 bits.
A whole decode step can therefore be recorded once as a command buffer and replayed with only a
few `npu.setr` for position-dependent values (KV length, cache addresses).

| opcode | function |
|---|---|
| GEMM | `C = α·A·op(B) + β·C + bias`, batched, with GQA batch mapping (b → b/bdiv). INT mode: A INT8, B INT4 or INT8, block-scaled in blocks of 32 along K: `acc = fma(float(Σ₃₂ a·b), sa·sb, acc)` (exact integer block dot, fused FP32 accumulate). FP mode: F32/BF16/F16 inputs, `acc = fma(a_k, b_k, acc)`. B is N×K (weights, K-cache) or K×N (V-cache), INT4 in both layouts; FP-mode A is M×K or stored K×M (`NPU_GF_A_KM`: each 64-byte beat of a K row scatters into the row banks under a byte mask), for the rank-K state update S += Xᵀ Y of a recurrent layer from X, Y with tokens as rows. Per-block or per-row scales. α or β may come per batch from a strided vector (a per-head decay of a recurrent state). |
| VEC | Runs a microprogram (≤128 uops, 1 KB, in memory) over a strided [rows × cols] view per batch, with 3 input and 2 output streams in any of F32/BF16/F16/I8/U8/I32/I64 (outputs also packed I4). 256-element chunks; 16 vregs, 8 scalar regs. Loads and stores address a stream's element (r, c) or, with flags, (r, c + cols/2) or (r, c + j·cols) for a uop constant j < 16 (`NPU_CAPS_LDOFF`: rows t + j of a [rows × cols] block read or written as one row, e.g. the depthwise causal conv of a window's T new rows in one pass, `CONVT_T`). |
| GATHER | Row gather by I32/I64 index list (embeddings). |
| COPY2D | Strided 2-D copy (KV-cache append, concat, layout changes). |
| SETR / LOADR / ADDR / STORER / BARRIER | P-register control and completion flags inside command buffers. |
| WAITR | Wait until a memory word reaches P[s2] (wrap-safe), re-reading it every s3 cycles, at most s4 reads (then error bit 8). With STORER it lets NPU tiles synchronise a tensor-parallel decode step among themselves, without the CPU. |

**Numerics** follow the RISC-V rules: canonical NaN, IEEE RNE, fused FMA. Integer GEMM is
bit-exact by construction. The transcendental microcode (exp, log, rcp, rsqrt, sqrt, tanh,
sigmoid, silu, sin, cos, erf, gelu) is built from 9-bit seed tables plus Newton/polynomial FMA
sequences. It is accurate to 0.5–6 ulp against float64 references
(`sw/pynpu/tests/test_accuracy.py`). An `EXP2` uop computes 2^a in hardware (fixed-point split, 64-entry
table, cubic correction; ≤ 1.04 ulp over 4M samples, exact integer specification in
`npu/func/vxu_ops.h`). Programs whose result is quantised to INT8 right away (decode softmax with P′
quantisation, fused SwiGLU/GeGLU/sigmoid-gate + Q8) use `exp(x) = EXP2(x·log2 e)`: 2 uops instead of the
14-uop Cody–Waite sequence that the library `exp` keeps.

## 4. NPU micro-architecture

### 4.1 Frontend (`npu/rtl/src/main/scala/npu/soc/NpuRoCC.scala`)

* An 8-deep command queue. `exec` launches the sequencer, which fetches each 128-byte descriptor
  over a dedicated DMA read client, resolves indirect slots with an opcode-specific table of
  address slots, executes control opcodes itself and hands compute descriptors to an engine.
* Engines run one at a time and share five read and two write DMA clients through a mux. A
  descriptor retires only after all its writes are acknowledged, so later descriptors and the CPU
  always see its results.

### 4.2 DMA (`soc/Dma.scala`)

* Clients see **virtual byte streams packed into 64-byte beats**, regardless of address
  alignment.
* The engine splits streams into cache-line TileLink Gets/Puts and translates each line, using an
  L0 per-client page cache in front of a shared Rocket TLB.
* Reads stay in order per client through a reorder buffer of `dmaReadSlots` outstanding lines.
* Each read client stages its next request while the current one issues, and the realigner takes a request's first
  line on the previous request's last beat, so one-line requests (a K×N operand row, a scale row) issue and return
  every cycle, and the reorder buffer reads four lines ahead into the realigner, so one client streams about a line
  per cycle. On the product tile at ~112 cycles of latency the W4A8 weight stream went from 51.1 to 61.4 B/cycle
  (96 % of the 64-byte port), QK over the K cache from 42 to 59.5, and P·V over the K×N V cache from 13 to 27.5
  (int8; its 32-byte rows on this tile cap it at 32), `docs/results/rtl_pv_dma.log`. With the headline MXU's
  128-column n-groups the K×N rows are whole lines and stream at the line rate (engine unit test).
* Re-alignment is done with 1024-bit shifters on both read and write paths.
* Writes use PutFull or PutPartial with byte masks.
* Page faults set a sticky error and return zeros.
* **Measured:** one GEMV weight stream sustains **29.1 B/cycle of the 32 B/cycle system bus (91 %)**
  in the full SoC (`NpuPerfConfig`, 64 slots, 4 L2 banks, 4 memory channels).

### 4.3 GEMM engine and MXU (`core/Gemm.scala`)

* **Loop nest:** batch → resident M-block (`mres·mt` rows of A and SA loaded once) → n-group
  (`nt·fmaLat` output columns) → K chunks (512 B of every B row, double-buffered, filled by a B/SB
  prefetcher that runs ahead independently).
* **Per cycle**, one (m-tile, n-subtile, k-block) triple issues to `mt × nt` lanes. Each lane:
  1. an exact 32-element INT8×INT4/INT8 dot product (adder tree);
  2. the scale product `sa·sb` (HardFloat FP32 multiply);
  3. a fused FP32 multiply-add into its accumulator, pipelined `fmaLat` deep. The pipeline registers
     sit at HardFloat's internal boundaries (pre-multiply | multiply-add | post-multiply | round;
     `MxuFp.fmaP`), so a single-pass compile meets timing without register retiming.

  Interleaving m-tiles and n-subtiles guarantees each accumulator is updated at most once per
  `fmaLat` cycles. This reproduces the ISA's *sequential* fused accumulation order exactly, so the
  RTL matches the C model bit for bit.
* **FP mode** reuses the same lanes at one K element per cycle (1/32 of INT throughput) for
  generic float GEMMs.
* **Epilogue:** `min(nt, 16)` lanes per cycle compute α, β·C, bias and bit-exact FP32→BF16/F16 RNE
  conversion, and pack the results into DMA write beats. With `NPU_GF_ALPHA_VEC`/`BETA_VEC` the epilogue
  first reads the batch's α or β (4 bytes, strided vector) on its read client.
  * The write packer accepts a step in the cycle a 64-byte beat leaves and ends a row with its last beat, so
    rows leave at the step rate.
  * Accumulates (β·C, the DeltaNet state update `S = g S + k dᵀ`) read the old C rows into a ring of the
    resident block's rows, from the block's compute on. The next block's old C rows are read during this block's
    rows, into slots already written out; within a batch the next block's base follows from this one's, so no
    multiplier. During a batch's last block the next batch's α/β (first, alone on the read client), old C and A
    rows are read too, when batches' C regions cannot overlap (`bsC ≥ ldc·2^⌈log₂M⌉`) and there is no bias.
  * The next M-block's A rows load during the epilogue of the current M-block's last n-group (the compute no
    longer reads the A banks); the A / SA request queues hold a whole block (`mres·mt` rows) in flight.
  * Unit TB, (16,32,4) tile, the 8-head rank-4 fp16 state update: 34,202 → 13,405 cycles (2.55×) at a 150-cycle memory
    latency (`docs/results/rtl_gemm_epilogue_packer.log`).
* **KN layout:** a transposed scatter into the B banks (`ByteBank`: one 64-byte-wide single-port array per
  column group with nibble write enables). A KN row write is element aligned, so each bank takes its column's
  element replicated across the word and a nibble mask selects the slot; INT4 (two columns per byte), INT8,
  16-bit and FP32 share the path. One masked write port maps onto 64-bit SRAM macros with a bit-write mask.

### 4.4 VXU (`core/Vxu*.scala`)

* **Program fetch:** one 1 KB read into a 128-entry uop store.
* **Prefetch walker:** a shadow interpreter of the data-independent PASS/ENDPASS/LD control flow
  runs ahead of execution. It issues merged stream reads (up to 4 KB) into per-stream converters,
  which turn them into FP32 lane words in 2-chunk FIFOs.
* **Memory ordering (`WFENCE`):** because the walker reads ahead, a descriptor may read memory it
  writes only after a `WFENCE` uop. The walker stops at the fence until execution has executed
  the same fence and every earlier store has been performed: store path empty and the DMA write
  ports report `done`, i.e. all their writes are acknowledged. Programs without a fence keep full
  prefetch. The two-pass decode softmax uses it to rescale, in a short third pass, the block
  scales it stored in the second.
* **Execution:**
  * 16 vreg banks, each `256/vlanes` words of `vlanes × 32` bits;
  * a 7-stage pipeline with a 4-stage HardFloat FMA and bypass;
  * "uniform" (scalar-valued) vregs computed in a single beat;
  * a 32-entry memo for loop-invariant scalar chains;
  * exact pairwise-tree reductions;
  * sequential SCAN, SEG32MAX and RMUL units;
  * an `EXP2` unit beside the FMA in every lane (same 4-cycle latency: fixed-point split, table + u,
    polynomial, scale and pack);
  * a store converter that applies the bit-exact RNE and saturation rules and packs INT4 outputs.

* **Several engines (`NpuParams.vengines`):** a tile may hold up to 16 engines, the first sharing the GEMM's DMA clients, each
  other with three read and two write clients of its own, all sharing one more client for program fetches. A VEC descriptor
  with `NPU_VF_ASYNC` goes to the first free engine and the sequencer moves on; a VEC without the flag then waits for all of
  them, and every other opcode waits for them and their writes (SETR and ADDR do not, so a split's address fix-ups run between its
  parts). `npu-llm` (`split_engines`) divides a VEC op by rows when its program never reads the row index, by batches when it
  never reads the batch index, into as many parts as earn an engine's start. The capability word reports the engines.

### 4.5 Verification

| level | method | status |
|---|---|---|
| ISA / functional model | numpy/torch references, ulp sweeps | 43 tests pass |
| Engine RTL | standalone Verilator TB with DMA model (latency, bandwidth, random stalls), vectors from the functional model, bit-exact | GEMM 15 cases (incl. KN INT4) + 8 debug cases; VXU 219 cases (incl. EXP2, INT4 stores, the npu-llm programs) at vlanes 8 (earlier sets also at 16/32/64); COPY 5 cases; all pass, including stress |
| SoC RTL | Chipyard Verilator (Rocket + L2 + DRAMSim/AXI memory), bare-metal C tests using the real instructions | copy/gather/command buffers, W4A8 GEMV/GEMM bit-exact; MLP block as one command buffer bit-exact |
| Linux | OpenSBI + Linux 6.12 + BusyBox on the RTL (and Spike) | boots; NPU apps pass from user space through virtual memory |
| Software | PyTorch backend, OpInfo sweep, end-to-end LLM | 100 % of tested OpInfo entries pass; Qwen3.5-0.8B on "npu" |

## 5. Software stack

* `sw/libnpu`: the runtime. It provides RoCC wrappers, a host-emulation backend through the
  functional model, command buffers, the resident microcode library, and a kernel library that
  maps strided tensor views to descriptors.
* `sw/torch_npu`: the PyTorch `npu` device (PrivateUse1).
  * About 70 native ATen kernels, plus W4A8 `npu::linear_w4a8`.
  * A zero-copy CPU fallback that aliases storages, which is legal because memory is unified.
  * Per-op statistics and descriptor traces.
* `sw/npu_llm`: a native inference engine for Qwen3.5 / Gemma 4. It uses command-buffer replay,
  an INT8 or INT4 KV cache (`--kv int4`: K with block-32 scales, V with one scale per token) and MTP
  speculative decoding. Decode attention runs the G query heads of a KV head as the rows of one GEMM, so
  each K/V chunk is read once per KV head. The Gated-DeltaNet decay is folded into the two state GEMMs
  (α and β per head), so the state is read twice and written once per token with no VXU pass over it.
* `sw/qemu`: QEMU linux-user with the Xnpu instructions, to run riscv64 PyTorch.
* `sw/baremetal`: SoC RTL tests. `sw/linux`: kernel patch, config and image build.

## 6. Physical design flow (`npu/syn`)

* Chisel elaborates to SystemVerilog through firtool. In synthesis mode, memories become black
  boxes (`--repl-seq-mem`) and their area is costed from TSMC 28HPC+ SRAM compiler data.
* Logic is synthesised with Synopsys Design Compiler T-2022.03 on TSMC 28HPC+
  (`tcbn28hpcplusbwp30p140`, TT 0.9 V 25 °C) at a 1 GHz target, optionally clock-gated
  (`SYN_GATE_CLOCK`) or retimed.
* Switching activity flows Verilator VCD → `vcd2saif` → DC `report_power`
  (`npu/syn/run_gemm_activity.sh` regenerates the GEMM windows).
* The same RTL is also synthesised with TSMC N7 cells (`SYN_TECH=n7`, `SYN_VT`, `SYN_VOLT`), which gives the
  measured N6 area and energy factors in `model/hw.py`. N4/N3 use published ratios to N7.
* Fusion Compiler and PrimeTime (`npu/syn/fc`) place, route and sign off a block. This calibrates the
  synthesis-to-layout area and power factors in `model/silicon.py`.
* **SRAM macros in layout.** `mk_macro_ndm.sh` builds FC reference libraries from the PDK's precompiled
  macro views (LEF + NLDM .lib → .db via Library Compiler → NDM via the library manager; nothing foundry-made
  enters the repo). `mem_macros.py` replaces every black-boxed memory with the smallest-area tiling of one
  macro type (high-speed single-port 64×64 … 1024×36, dense 4096×64; columns across the width, banks across
  the depth, bit-write masks from the memory's mask granularity), or flops for arrays of ≤ 16 words. A
  one-read/one-write memory reads and writes in the same cycle and must behave as the RTL's memory model (a
  same-cycle or later write to the word being read shows on the read output): it becomes true dual-port macros
  (precompiled TSMC 256×32 UHD dual-port SRAM, write on port A, read on port B) with a forwarding register, or
  flops written as that model, whichever is smaller (`macro_tb_gen.py --ref`: every wrapper equivalent to the
  behavioural memory it replaces). Up to P&R v7 such memories sat on single-port macros that served only the
  write on a collision; the gate-level simulation showed that this breaks the NPU (`docs/verification.md`). `fc.tcl` places the macros with `create_placement -floorplan` and keepout halos, then
  optimises, routes and signs off as before; `fc_summary.tcl` reports core, macro and standard-cell areas.
  `run_engine_pnr.sh` runs the whole flow for one engine. The 8-lane GEMM engine (192 macros, 1.20 mm²) first
  routed with −0.33 ns on its SRAM-read → byte-select → 32-term adder-tree path, which DC never saw because it
  black-boxes the memories. Gemm.scala now registers the selected operands (one more pipeline stage). The
  re-run reaches −0.05 ns reg→reg at 1 GHz with standard cells of 486k µm², down from 720k, and a 2.60 mm² core
  (`docs/results/pnr/`).
  The whole Linux SoC (`run_soc.sh NpuLinuxConfig`: Rocket, L1s, L2, the NPU with DMA/TLB, buses, peripherals)
  places and routes in 18.5 h. The core is 7.57 mm² with 244 SRAM macros (2.55 mm²) and 1.29 mm² of standard
  cells. PrimeTime shows −0.67 ns reg→reg at 1 GHz and 11k DRC shorts. Every one of the 400 worst endpoints is a
  GEMM C/bias buffer fed straight from the DMA's read reorder buffer through the 1024-bit realignment shift, so
  the DMA now registers each read response (one-entry pipe queue, full throughput, one cycle of latency).
  That alone made it worse (v2, −0.94 ns): the path moved into the reorder buffer's own flop-array read mux.
  The reorder buffer is now a synchronous-read memory (an SRAM macro) that is read one line ahead into a
  2-entry skid queue. With that change (v3, 13.2 h, 300 macros, 8.47 mm² core, 1.09 mm² of standard cells,
  9.7k DRCs, 786 mW vectorless), reg→reg is −0.21 ns with 1,116 violators (v2 had 2,910). No DMA path is left.
  The worst endpoints are the VXU's own −0.21 ns paths, the same ones the standalone VXU run shows, so the
  SoC as routed closes at ~830 MHz.
  The v3 critical paths, and the RTL fix for each:
  * VXU store drain (−0.21 ns): staging-SRAM read → lane select → dtype conversion → 512-bit beat shift
    in one cycle. The drain is now two stages (convert, then place and pack).
  * VXU prefetch walker (−0.18 ns): uop-store read → decode → next pc. The walker now runs from a
    registered uop that is refilled with the next one as the pc steps, at one bubble per END/ENDPASS.
  * VXU load staging (−0.16 ns): the Chisel sync-read queue's SRAM address depends on the consumer's
    `deq.ready`. Staging and store-data FIFOs are now `SramFifo` (registered read address, read-ahead
    into a 3-entry flop skid).
  * SEG32MAX (−0.17 ns): VRF read → fmax tree → segment merge. It now has a register between the tree
    and the merge.
  * DMA write path (−0.16 / −0.10 ns): write-data queue-head mux → 512-bit byte realignment → TileLink
    A buffer. The realignment now reads a one-entry pipe register.
  VXU unit tests pass 219/219 at 8, 16 and 64 lanes, for +0.35–0.63 % cycles. The SoC regression
  (`scripts/rtl_regress`, `docs/results/rtl_regression_timing4.log`) passes with identical tiny2 tokens, at
  −0.3 % tok/s, +1.8 % warm-GEMV cycles and +0.1 % MLP-block cycles. v4, the P&R re-run, reaches −0.10 ns reg→reg (TNS −19.9 ns, 796 violators; ~910 MHz as
  is). Its worst endpoints are the DMA's two realignment shifters (write-data register → 1024-bit shift →
  TileLink A buffer; read skid-queue head → shift → response queue) plus the VXU SEG32MAX stack
  (≤ −0.05 ns); the next RTL registers the realigned write line one cycle ahead and heads the read skid with
  a register. v5, with those two registers (`docs/results/pnr/soc_linux_v5.json`), reaches **−0.05 ns reg→reg**
  (TNS −1.42 ns, 166 violators; ~950 MHz as is) at the same area and power (680 mW vectorless), with 1,514 route
  DRCs (v4: 14,085). No DMA path remains; the rest is a VRF SRAM address input and the speculative SEG32MAX
  accumulator in the VXU, a few GEMM epilogue FP registers and the Rocket divider.
  The VXU alone with the fixed RTL (`vxu_l8_v2`) reaches −0.02 ns reg→reg at 1 GHz (was −0.21 ns). The
  congestion flow (`FC_CONG=1`: pin-density-aware placement, high-effort routing, a final incremental
  detail route; `vxu_l8_v2c`) cuts its route DRCs from 4,149 to 1,517 (−63 %) for +1 % standard-cell
  area and −0.07 ns reg→reg, so the next whole-SoC run uses it.
  `run_soc.sh` applies the same flow to a whole Chipyard `ChipTop` (Rocket, L2, NPU, peripherals) with a
  TSMC clock-gate cell for Chipyard's `EICG_wrapper` and asynchronous JTAG / serial-link clocks.
