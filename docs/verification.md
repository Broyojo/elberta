# Verification report

All results below are reproducible from this repository. The commands are given per level.
"Bit-exact" means the RTL output bytes are identical to the functional model's output for the
same descriptors and inputs.

## 1. Golden reference: functional model (`npu/func`)

The C++ model of every Xnpu instruction and descriptor is the single golden reference. The RTL
testbenches, the Spike and QEMU ISS extensions, and the host-emulation backend of the PyTorch
device all execute the same code.

| suite | what | result |
|---|---|---|
| `sw/pynpu/tests/test_func.py` | GEMM (INT8×INT4 / INT8 block-scaled; bit-exact against an independent numpy fp32-FMA reference), KN/batched/GQA/bias/β, BF16 GEMM, Q8 quantiser, ~20 VEC functions against torch, reductions, ROPE, RMS/LayerNorm, GATHER/COPY2D, P-register indirection | 31 pass |
| `sw/pynpu/tests/test_accuracy.py` | 2¹⁶-point sweeps of the microcoded transcendentals against float64; special values | 12 pass; see the table below |
| descriptor validity (`npusim.cpp`, `npusim_vec.cpp`) | the model rejects exactly what the RTL engines reject (`NPU_ERR_ENGINE`): VEC column strides other than 0 / 1, int4 VEC inputs, packed-int4 output rules, GEMM K = 0 or K × elemsize(A) above the A row, non-float C / scales. Before this, host emulation executed descriptors the RTL rejects, and PyTorch end-to-end generation stopped on the FPGA SoC; with the old lowering 20 of torch_npu's 134 tests now fail on the model | the lowering never emits them: 135/135 torch_npu tests pass |

| function | max rel. error | max ulp |
|---|---|---|
| exp | 7.2e-8 | 0.8 |
| log | 9.1e-8 | 1.1 |
| rsqrt / sqrt | 1.2e-7 / 1.6e-7 | 1.5 / 2.3 |
| recip | 5.9e-8 | 0.5 |
| tanh | 1.3e-7 | 1.3 |
| sigmoid / silu | 1.4e-7 / 1.6e-7 | 2.2 / 2.1 |
| sin / cos | 1.3e-7 | 1.7–1.8 |
| erf | 4.5e-7 | 6.3 |
| gelu / gelu_tanh | ≤ 3e-5 (tail conditioning of the fp32 argument) | – |
| `EXP2` uop (hardware, 4M samples over [−130, 130] incl. tiny/subnormal arguments) | – | 1.04; specials and the ±128 / −126 boundaries exact |
| fast exp / sigmoid of the int8-quantised programs (EXP2 + one-step reciprocal) | ≤ 1 ulp + \|x\|·2⁻²⁴ / ~2⁻¹⁴ | consumers quantise to int8 (step 2⁻⁷) |

## 2. Engine RTL unit tests (`npu/rtl/unit`)

* **How it runs.** Each engine is elaborated on its own from Chisel. A Verilator testbench
  (`tb/engine_tb.cpp`) models the five read and two write DMA ports as byte streams over a sparse
  memory, with configurable latency (`+lat`), bandwidth in 64-byte beats per cycle (`+bw`),
  requests in flight (`+depth`) and random back-pressure (`+stall`).
* **Test vectors.** `gen_tests.py` runs every case on the functional model and records the input
  and expected-output memory images.

| engine | configurations | cases | default | stress `+lat=200 +bw=0.3 +stall=30` |
|---|---|---|---|---|
| GEMM / MXU | (mt, nt, fmaLat) = (2,4,4), (1,4,2), (4,8,4), (8,8,4) for the current set; earlier sets also (2,32,4); 4 prefetch slots | 18 regression (incl. KN INT4 with odd N / padded stride / two K chunks / row scales, and per-batch α/β vectors) + 9 directed debug + 6 performance | all bit-exact | all bit-exact (earlier set) |
| GEMM, old-C ring epilogue | (4,8,4) mres 2 (the FPGA tile) at `+lat=1 / 40 / 150` and stress; (2,4,4), (1,4,2) mres 1, (8,8,4), (4,8,4) mres 1 at `+lat=1 / 150` and stress | 22 (3 new: a decode-shaped rank-1 update 128×128, accumulates ending in a partial block with f32 / bf16 C, bias + accumulate) | all bit-exact; no case slower than the previous epilogue, rank-1 2.0× / 3.5× / 5.8× faster (`docs/results/rtl_gemm_epilogue_ring.log`) | – |
| GEMM, epilogue at the step rate + next-block old-C prefetch (the write packer takes a step in the cycle a beat leaves and ends a row with its last beat; the next block's old C rows, same batch, are read into the ring during this block's rows, paced by the rows written) | (4,8,4) mres 2 (the FPGA tile), (2,4,4) mres 2, (4,32,4) mres 2 at `+lat=1 / 25 / 150` and `+stall=3`; (16,32,4) mres 2 at `+lat=25 / 150` | 22 + 4 DeltaNet state updates (rank 1 / 4, fp32 / fp16 state, 2 or 8 heads of 128 × 128) | all bit-exact. FPGA tile, rank-1 fp32 update: 10,403 / 12,142 / 28,391 → 8,355 / 9,134 / 23,655 cycles at latency 1 / 25 / 150; (16,32,4) tile, rank-4 fp16, 8 heads: 19,032 / 34,202 → 14,698 / 30,344 at latency 25 / 150; with the A prefetch and MR-deep A queues 12,644 / 14,887. The same 26 cases bit-exact at mres 4 and 8 ((4,8,4), (2,4,4), (8,16,4); up to 64 resident rows) (`docs/results/rtl_gemm_epilogue_packer.log`) | – |
| GEMM, buffer read gating (a bank read only on its row tile / column group's step, rows below M, and when its 64-byte word changes; the macro output holds the word in between) | (2,4,4) mres 2, (1,4,2) mres 1, (8,8,4) mres 2, (4,8,4) mres 1 and 2, each at `+lat=1 / 150` and stress | 22 | all bit-exact (`docs/results/rtl_gemm_read_gating.log`). Negative control: the same RTL on firtool's raw memory model (X after an idle cycle) fails 22/22, so the held-word path is exercised. The unit flow now gives firtool's memories the macro read-port behaviour (`npu/rtl/unit/hold_mem.py`), as the SoC simulation (`*.top.mems.v`), the FPGA build and the P&R macro wrappers already have | – |
| VXU | vlanes 8, 16, 64 for the current set (earlier sets also 32) | 219 (incl. the EXP2 uop over its full range and specials, packed INT4 stores, INT4 quantisers, and the npu-llm programs on their engine stream layouts) | all bit-exact | all bit-exact (earlier set; also `+lat=7 +bw=2 +stall=60`) |
| COPY / GATHER | – | 5 (incl. back-to-back GATHERs that leave indices unused in a beat) | pass | pass |

Bugs found and fixed at this level:
* **GEMM:** prefetch-slot reuse while a fill was still in flight; Chisel width wrap-arounds in
  shift and mask arithmetic; firtool silently dropping write masks on multi-port Vec memories,
  fixed by `ByteBank`; a Scala initialisation-order NPE.
* **VXU:** the program image was missing from the test vectors (a test-harness bug).
* **VXU:** the engine's two-pass decode softmax read back, in a third pass, block scales it had stored in
  its second pass. The VXU's prefetch walker had already issued that read, so it returned stale
  data. The ISA gained a `WFENCE` uop: the walker waits until execution reaches the fence and the
  DMA write ports report every earlier write done. Found by the new LLM-program conformance cases
  (`vxu_llm_317`, the only failure at all four widths).

## 3. SoC RTL (Chipyard: Rocket RV64GC + NPU + coherent L2 + memory)

Bare-metal C programs (`sw/baremetal`) use the real custom instructions. Expected results come
from the functional model.

| test | config | result |
|---|---|---|
| `test_hello`, `test_copy` (COPY2D unaligned and strided, GATHER, command buffer with SETR / indirect / ADDR / STORER, FENCE, PERF) | NpuRocketConfig | PASS |
| `test_gemm`: W4A8 GEMV 1×256×1024 and GEMM 8×64×512 | NpuRocketConfig, NpuPerfConfig, NpuLinuxConfig | PASS (bit-exact) |
| `test_vec`: VEC ADD with broadcast | NpuRocketConfig | PASS |
| `test_ksplit`: GEMMs longer than the A buffer, split by the sequencer. One is a W4A8 ACCUM GEMM with K = 20480 (5 chunks; β and bias applied once). One is an attention P·V shape whose K = 19 999 comes from a P-register. Also checks the capability word | NpuLinuxConfig (4 KB A buffer) | PASS (bit-exact; data exact under any chunking, checked against the functional model at 16/4/1 KB). Regression cycles unchanged; tiny LLM tokens identical (`docs/results/ksplit.log`) |
| `test_pv`: attention-shaped GEMMs (decode P·V over a K×N int8 / int4 V cache, P·V over a transposed V, QK over the K cache; 4096 tokens, 4 query heads per KV head), throughput only | product tile at ~112-cycle latency (`NpuPerf1PortLat80Config`) | PASS. Found the K×N P·V at 13 B/cycle (int4 8) against 42–46 for N×K; with the DMA read-path change 22 (int4 12), QK 47.5; full regression and tiny LLM tokens identical (`docs/results/rtl_pv_dma.log`) |
| `test_mlp`: one `npu.exec` of 6 descriptors (RMSNorm → Q8 → W4A8 GEMM → SwiGLU → Q8 → W4A8 GEMM + residual) | NpuRocketConfig | PASS (bit-exact; 49.0k cycles, 51.4k after the GEMM timing fixes) |
| whole regression after adding streaming descriptor prefetch and the 4-entry VXU program cache | NpuRocketConfig | PASS; VXU unit tests 185/185 (now 209/209) |
| `test_copy`, `test_gemm`, `test_mlp` on an out-of-order host | NpuBoomConfig (SonicBOOM) | PASS (bit-exact; MLP 49,056 cycles) |
| `test_gemm` on a 64-byte system bus: one NPU DMA port, L2-resident W4A8 GEMV 1×256×1024 | NpuPerf64Config | PASS (bit-exact); 52.9 weight-bytes/cycle (83 % of the port, startup included); 28.8 from DRAM |
| `test_waitr`: LOADR → STORER round trip; WAITR held until the CPU writes the word (no early copy, NPU busy meanwhile); WAITR with a 4-read budget ends with `NPU_ERR_WAIT_TIMEOUT` and later descriptors still run | NpuDualPerf64Config | PASS (`docs/results/rtl_test_waitr.log`) |
| `test_tpsync`: two NPU tiles run 4 tensor-parallel steps of two dependent layers (W4A8 GEMV 1024→256, FP32 GEMV 256→256) from one `npu.exec` each, synchronised by STORER/WAITR barriers | NpuDualPerf64Config | PASS (bit-exact vs one NPU); 6,211 vs 11,476 cycles per step (1.85×), ≈ 240 cycles per barrier (`docs/results/rtl_test_tpsync.log`) |
| `test_tpsync4`: the same on four tiles | NpuQuadPerf64Config | PASS (bit-exact); 3,743 vs 11,483 cycles per step (3.07×), ≈ 436 cycles per barrier (`docs/results/rtl_test_tpsync4.log`) |
| Bare-metal `npu-llm --tiles T`: tiny Qwen3.5 (H 512, 3 DeltaNet + 1 attention layer, 6.9 MB per token), prefill + 8 greedy decode steps, the graphs split per tile with WAITR/STORER barriers | NpuDualPerf64Config (T = 1, 2), NpuQuadPerf64Config (T = 4) | PASS: tokens `693 179 11 544 934 477 575 315` on 1, 2 and 4 tiles, identical to host emulation. No speedup: 494k, 495k and 521k cycles per decode step. The weights (6.9 MB, larger than the L2) come from the simulated DRAM (29 B/cycle measured for one cold port), and the rest of the step is tile-0 vector work. Measured separately (`test_tpcold4`, a 4.7 MB W4A8 GEMV from cold DRAM), one NPU streams 24.1–24.2 B/cycle, two NPUs together 27.8 and four 29.4 (`test_tpcold`, `test_tpcold4`), so the simulated DRAM is the limit. The performance model with that shared bandwidth predicts 454k, 419k and 423k cycles. Tiles pay off when the memory system has more bandwidth than one port, as with L2-resident weights (`test_tpsync`: 1.85× / 3.07×) or the product's LPDDR5X (5 ports' worth). Logs: `docs/results/rtl_npu_llm_tiny3_tiles{1,2,4}.log` |
| Regression after the post-route timing fixes (GEMM operand register, registered DMA read responses, then the DMA reorder buffer as a synchronous-read SRAM with prefetch): `test_hello`, `test_copy`, `test_gemm`, `test_vec`, `test_mlp`, `test_waitr`, bare-metal `npu-llm` tiny Qwen3.5 | NpuRocketConfig | PASS after each change; tokens `73 489 503 405 782 509 490 889` identical to host emulation, decode 5,305 → 5,206 tok/s at 1 GHz with the SRAM reorder buffer; `test_tpsync` and `test_waitr` pass on two tiles, the L2-resident GEMV steps 6 % slower (12,146 vs 11,476 cycles per step) from the extra read latency (`docs/results/rtl_regression_dmareg.log`) |
| Regression after the SoC v3 timing fixes (pipelined VXU store drain, registered walker uop, `SramFifo` load/store staging, SEG32MAX register, DMA write-data register), `scripts/rtl_regress` | NpuRocketConfig | PASS; tokens identical; tiny2 decode 5,206 → 5,190 tok/s, warm GEMV 6,283 → 6,397 cycles, MLP block 48,773 → 48,810 (`docs/results/rtl_regression_timing4.log`). All of these regressions use the harness's fixed-latency memory model; with `+dramsim` (DRAMSim2 LPDDR) the same build gives 4,357 tok/s and 6,767 GEMV cycles |
| Regression after the SoC v4 timing fixes (DMA write line realigned into a register one cycle before issue; read skid headed by a register), `scripts/rtl_regress` | NpuRocketFastMemConfig (= NpuRocketConfig parameters) | PASS; tokens identical; tiny2 decode 5,190 → 5,120 tok/s (−1.4 %), warm GEMV 6,397 → 6,495 cycles, GEMM M=8 4,344 → 4,282, MLP block 48,810 → 48,817 (`docs/results/rtl_regression_timing5.log`) |
| Regression after the 3-line DMA read skid (issue one read per cycle; 35.7 → 51.2 B/cycle cold weight stream in `test_stream`, `docs/results/rtl_stream_skid_ab.log`), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; tiny2 decode 5,120 → 5,139 tok/s, warm GEMV 6,495 → 6,309 cycles, GEMM M=8 4,282 → 4,331, MLP block 48,817 → 48,786 (`docs/results/rtl_regression_skid3.log`) |
| Regression after deepening the DMA per-client request queue from 4 to min(read slots, 32) (it bounded the requests in flight: 32 lines for a GEMM B stream, 4 for its scale stream; at a ~112-cycle memory latency a W4A8 weight stream fell from 51 to 21 B/cycle, now 51.1 B/cycle at that latency, `docs/results/rtl_stream_latency.log`), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; tiny2 decode 5,139 → 5,299 tok/s, warm GEMV 6,309 → 6,561 cycles, MLP block 48,786 → 48,674 (`docs/results/rtl_regression_metaq32.log`) |
| Regression after the VXU resident-program flush on `npu.cfg TLB_FLUSH` (programs are cached by virtual address; one cached under one address space must not hit under another), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; all cycle counts as before except tiny2 decode busy 1,065,213 → 1,064,700 (`docs/results/rtl_regression_progflush.log`) |
| Regression after the DMA hit-under-miss arbitration (a client whose translation misses passes its turn on, so the others keep issuing during the page walk), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; bare metal has no translation, so every cycle count is unchanged except tiny2 decode busy 1,064,700 → 1,066,034 (`docs/results/rtl_regression_hum.log`) |
| Regression after the GEMM epilogue's old-C ring (old C rows of the resident block read ahead, from the block's compute; rows pipelined back to back), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; tiny2 decode 5,297 → **5,938 tok/s (+12 %)**, NPU busy 1,066,034 → 922,302 cycles (its DeltaNet rank-1 updates), warm GEMV 6,561 → 6,427, GEMM M=8 4,359 → 4,126, MLP block 48,674 → 48,480 (`docs/results/rtl_regression_ring.log`) |
| Regression after the GEMM epilogue packer at the step rate + next-block old-C prefetch (commit e41c414), VCS | NpuPerf1PortLat80 | PASS (all 8 bare-metal tests); tiny2 tokens identical, decode NPU busy 370,682 → 364,238 cycles (−1.7 %: its DeltaNet heads are 64 × 64); every other cycle count within ±0.7 %; with the A prefetch for the next mBlock (a322c9d): PASS, tokens identical, decode busy 355,802 (−4.0 % against the v12 RTL); with the A / SA request queues MR deep (a19faa1): PASS, tokens identical, cycle counts unchanged (this tile's blocks have <= 8 rows); with the cross-batch prefetch (183142b): PASS, tokens identical, decode busy 354,212 (−4.4 % against the v12 RTL); with the DMA zero flag replicated per 64 bits (36243fe): PASS, tokens and every cycle count identical (`docs/results/rtl_regression_epilogue.log`) |
| GEMM A operand stored K × M (`NPU_GF_A_KM`, 941c552): unit regression on five tiles at memory latency 1 / 25 / 150 and stalls (GEMM 22, state 6, chunk 8 cases incl. the A_KM state update), and the SoC regression (VCS) with `test_akm` (the batched DeltaNet update with A row-major and K × M against a CPU reference) | 5 GEMM-engine tiles; NpuPerf1PortLat80 | PASS, all 63 suite runs and all 9 bare-metal tests; tiny2 tokens identical. The A_KM update costs 2,016 cycles per pair on the 16 × 32 tile at latency 150 (row-major 1,649; the identity transpose it replaces 5,936) (`docs/results/rtl_regression_akm.log`) |
| GEMM A prefetch for A stored K × M (7cf7847): unit regression (gemm, state, chunk) on three tiles at latency 25 / 150 and stalls | 16×32, 4×8, 8×16 GEMM tiles | PASS; the A_KM update 105,525 → 101,980 cycles per 64 pairs at latency 150 |
| npu-llm deferred DeltaNet chunk over the T real rows (fe38c2a) | Qwen3.5-0.8B batched MTP, host emulation, k = 2 / 3 / 4, B = 4 / 9 | bit-identical (6 / 6), −11 % descriptors at k = 4 |
| npu-llm chunk as two batched GEMMs (fe38c2a), against the chained form and per-token slots | Qwen3.5-0.8B, production and fp32 numerics | equal to fp32 rounding; with fp32 numerics the texts follow the per-token reference longer than the chained form (`docs/results/dn_chunk_gemm.log`) |
| Verify conv batched over the sequences (f935109); the one-pass conv CONVT_T (28514ac) | Qwen3.5-0.8B batched MTP / decode | both bit-identical (4 / 4 and 5 / 5 runs) |
| VXU LD / ST row offsets (NPU_CAPS_LDOFF, 28514ac): VXU unit tests incl. CONVT_3 / CONVT_5 at C = 600 (row offsets mid-beat) | VXU at 8, 16, 64 lanes | PASS, 219 / 219 cases at each width (`docs/results/vxu_ldoff.log`) |
| GEMM column-group skipping (NPU_CAPS_GSKIP, 2841a3b): unit regression (gemm, state, chunk, chunk8) at latency 25 / 150 and stalls | 16×32, 4×8, 8×16 tiles; the headline tile (mres 16) | PASS, every other case's cycles unchanged; the grouped dot products 806 → 344 cycles per pair (`docs/results/gemm_gskip.log`) |
| PyTorch (Debian riscv64, `torch_npu`) on the FPGA board, socperf_v17 + linux-torch8g-v2: matmul, 27-kernel bit-exactness, 24 single ops, kernel unit tests, Qwen3.5-0.8B W4A8 generation through transformers | VCU128, two VXU engines | 27/27 and 24/24 identical to host emulation; 130/133 (the two failures a stale op-name check, fixed: 133/133 on the host); 8/8 tokens identical to host and CPU (`docs/results/fpga/v17/torch_fpga_v17.log`) |
| VXU engines side by side (NPU_VF_ASYNC, `test_veng`): whole against split, more parts than engines, a fence after all-async parts, a copy after async parts, SETR between parts | NpuPerf64V2Config, NpuPerf64V4Config | PASS; 1.89× on two engines, 3.31× on four, compute-bound (`docs/results/vxu_engines.log`) |
| VEC ops over the engines in npu-llm (`split_engines`) | Qwen3.5-0.8B, host emulation, E = 1 / 2 / 4, tiles 1 / 3, B = 1 / 4 / 9, k = 3; bare-metal tiny2 on the 2- and 4-engine SoC RTL | bit-identical (12 / 12); tiny2 tokens 73 489 503 405 782 509 490 889 on 1, 2 and 4 engines, prefill −20 / −26 %; one-engine regression PASS; on the board (socperf_v17): regression PASS, test_veng 1.89 ×, Qwen3.5-9B texts identical with one or two engines at B = 4 / 16 / 32 |
| npu-llm --dn-lazy (1383e0a) and --dn-lazy-r R (903f8ec) | Qwen3.5-0.8B, R = 2 / 3 / 4, B = 1 / 4 / 9, k = 2 / 4 | R = 2 bit-identical to the previous build (12 / 12), R = 3 / 4 at the rounding level against per-token slots (`docs/results/dn_lazy.log`) |
| FPGA socperf_v14 / v15 / v16 (A_KM; + LDOFF; + GSKIP): on-board regression incl. test_akm, Qwen3.5-9B batched MTP at B = 4 / 16 / 32 | VCU128 | PASS each; texts identical across every A/B pair (two-GEMM chunk vs model, one-pass vs two-pass conv, grouped vs per-pair dots, R = 4 vs 2), steps within 4–7 % of the model (`docs/fpga.md`) |
| Regression after gating the VXU register-file reads (a bank read only for a uop operand or the speculative unit; gate-level SAIF showed the 64 VRF macros enabled every cycle, 0.50 of 0.66 W idle), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; every cycle count unchanged except tiny2 decode busy 922,302 → 922,864 (+0.06 %) (`docs/results/rtl_regression_vrf.log`) |
| Regression after gating the GEMM operand-buffer reads (a bank read only on its row tile / column group's step, rows below M, a new word only when it changes), `scripts/rtl_regress` | NpuRocketFastMemConfig | PASS; tokens identical; **every cycle count identical** to the previous regression (`docs/results/rtl_regression_gemm_gating.log`) |
| FPGA (VCU128, `NpuFpgaConfig` at 50 MHz, DDR4): the same bare-metal regression over PCIe/HTIF, then Linux 6.12 with the NPU tests and `npu-llm` in user space | NpuFpgaConfig | all PASS; tiny Qwen3.5 tokens identical to RTL simulation and host emulation, bare metal and under Linux (`docs/fpga.md`, `docs/results/fpga/`) |
| `test_mcbw`: two tiles, each with an NPU and its own master port, stream the same L2-resident W4A8 GEMV at once | NpuDualPerf64Config | PASS (bit-exact on both); 101.1 weight-bytes/cycle aggregate vs 53.1 for one port alone (95 % of linear); with four tiles (NpuQuadPerf64Config, `test_mcbw4`) 166.3 B/cycle (78 %, same weights read in lockstep) |
| `test_tpbw`: a W4A8 GEMV split by output columns across NPU tiles, 8 descriptors per command buffer, outputs assembled and checked | NpuDualPerf64Config, NpuQuadPerf64Config | PASS (bit-exact); 54.3 weight-bytes/cycle on one NPU, 96.3 on two, 148.9 on four |
| `test_mc`: both harts each drive their own NPU concurrently (W4A8 GEMV, bit-exact check per hart) | NpuDualRocketConfig | PASS (21.7k cycles per hart, running at the same time) |
| `test_uart`: console throughput probe | NpuLinuxConfig | 1.25k cycles/char at 3.69 Mbaud |

Bugs found at this level:
* An illegal-instruction trap for funct3 = `{xd, xs2}`: Rocket only decodes forms where xs2
  implies xs1, so the ISA was changed and GETR/PERF now take their index in rs1.
* A **TileLink A-channel source-ID reuse**, caught by the TileLink protocol monitor, when a write
  issued in the same cycle as another write's acknowledgement (a last-connect hazard). Fixed in
  `soc/Dma.scala`.

## 4. Operating system

| platform | result |
|---|---|
| Spike ISS + `xnpu` extension (`sw/spike`; functional model behind the hart MMU) | OpenSBI v1.6 → Linux 6.12.48 boots. **User-space programs run W4A8 GEMV/GEMM, the MLP block and VEC on the NPU through virtual addresses**: all PASS. |
| RTL simulation (NpuLinuxConfig: Rocket + NPU, multithreaded Verilator, 5–15k cycles/s) | OpenSBI v1.6 → Linux 6.12.48 → BusyBox init on the RTL. **User-space programs run W4A8 GEMV/GEMM (27,862 / 18,982 cycles), the MLP block (98,512 cycles, 8 descriptors) and VEC on the NPU through virtual addresses: all PASS, bit-exact**, `init done` at about 453M simulated cycles (11 h of simulation). Console log: `docs/results/linux_rtl_boot.log`. |
| RTL simulation, dual core (NpuDualLinuxConfig: 2 × Rocket + NPU) | SMP Linux brings up both harts (`smp: Brought up 1 node, 2 CPUs`; `/proc/cpuinfo` lists harts 0 and 1). The same user-space NPU programs all PASS, bit-exact. Log: `docs/results/linux_rtl_smp_boot.log`. A second SMP boot also runs the native `npu-llm` (riscv64 Linux build, tiny Qwen3.5: prefill + 8 decode steps, 93 descriptors per step, one `npu.exec` per step) from `/bin`: tokens `73 489 778 478 58 668 478 471`, identical to the same binary under the Xnpu QEMU (that binary predates a later numerics fix, hence different tokens from the bare-metal runs). Log: `docs/results/rtl_linux_smp_boot20.log`. |
| Native LLM engine on the RTL SoC (`sw/npu_llm/bm`: bare-metal `npu-llm`, model linked into the image) | A tiny random-weight Qwen3.5 (3 Gated DeltaNet + 1 gated-attention layer, Q4) runs prefill + 8 greedy decode steps, one `npu.exec` of 93 descriptors per step (GATHER, COPY2D, P-register ADDR, INT/FP GEMMs, the LLM VXU programs): **tokens identical to host emulation, QEMU and Spike**, about 300k cycles per decode step on the smallest NPU configuration. Log: `docs/results/rtl_npu_llm_tiny.log`. Re-run on the RTL with the EXP2 uop and its microcode, nibble-masked B banks, KN INT4 GEMM, packed INT4 stores and f32 P′ scales: **with an INT8 and with an INT4 KV cache, tokens identical to host emulation** (73 489 503 405 782 509 490 889; 294.6k cycles per step). Logs: `docs/results/rtl_npu_llm_tiny_exp2_int8.log`, `..._int4.log`. With the Gated-DeltaNet decay folded into the state GEMMs (per-batch α/β, 90 descriptors per step): tokens again identical for INT8 and INT4 KV (`..._folded_*.log`). That first version fetched the per-batch scale with a blocking read in every epilogue and made the step slower (327k cycles); with the scale prefetched once per batch and old-C rows double-buffered, the step takes 287.6k cycles (−2.4 % against the unfolded 294.6k), tokens again identical for INT8 and INT4 KV. The current software with the Hadamard-rotated INT4 KV cache (94 descriptors per step, four FP32 rotation GEMMs per attention layer): tokens identical to host emulation (73 489 503 323 331 1001 965 102; `..._int4rot.log`). |
| Spike + Xnpu, full system with PyTorch (`sw/linux/spike_torch.sh`) | Our kernel boots a Debian riscv64 userspace (1.4 GB initrd, 16 GB RAM). `import torch, torch_npu` (PyTorch 2.12.1) works, an NPU matmul matches the CPU exactly, and the 27-kernel `bitexact.py` set gives **27/27 SHA-256 digests and descriptor counts identical** to host emulation and to QEMU linux-user. Here the NPU translates through the kernel's Sv39 page tables of a pinned (`mlockall`) Python process. Log: `docs/results/spike_pytorch.log`. **Qwen3.5-0.8B W4A8 greedy generation (transformers 5.19) on the same stack: 8/8 tokens equal to host emulation and to the CPU W4A8 reference** (18,523 NPU descriptors, `docs/results/spike_pytorch_qwen.log`). |
| FPGA (VCU128, product NPU tile `socperf_v3`, 50 MHz), full system with PyTorch (`fpga/host/mktorch.sh`, `sw/linux/build_fpga.sh NpuFpgaPerfConfig torch`) | Debian riscv64 PyTorch 2.12.1 + riscv64 `torch_npu` on the RTL NPU: NPU matmul exact vs CPU; **`bitexact.py` 27/27 digests and descriptor counts identical to host emulation**; `opdiff.py` 24/24 single ops identical element by element (`docs/results/fpga/torch_fpga_v3.log`). The first runs gave 21/27 and found the `npu.fence` reply not being waited for (fixed in libnpu and the kernel) plus two translation-lifetime gaps (kernel TLB flushes now flush the NPU; VXU program cache dropped on NPU TLB flush), see `docs/fpga.md` |

Kernel findings:
* At 115200 baud the simulated UART turned every console line into millions of cycles. The
  Linux config now runs the UART at 32 × 115200 (`WithUARTInitBaudRate`), and `build.sh` adds
  the matching `current-speed` to the device tree, which OpenSBI uses for the divisor.
* OpenSBI spends most of its ~15M cycles before the banner walking the device tree
  (`fdt_next_tag`), so it is slow on a 15k cycles/s simulator, not stuck.
* Kernel boot time on the RTL is dominated by work Spike makes free. Spike advances its timer one
  tick per 100 instructions, so idle time costs nothing; the RTL pays real cycles while idle.
  Fixes for simulation:
  * advertise a 100× slower timebase to the kernel (`SIM_TIMEBASE`);
  * set the RISC-V timer's minimum delta to 1 tick (`SIM_FAST_TIMER`; 100 ticks cost ~100k
    cycles per idle wait);
  * disable the boot-time crypto self-tests and the 512 legacy PTY nodes.
  Measured with `initcall_debug`, the same initcalls take about 2× Spike's instruction count in
  cycles, i.e. IPC near 0.5.
* **An apparent SMP hang was not a hardware bug.** On the RTL, SMP kernels stopped in initcalls
  that wake another kernel thread and wait for it (`percpu_counter_startup`, `kswapd_init`; the
  stall point varied between runs). A PC sampler added to the testbench showed the hart busy in
  `get_next_block`, the bzip2 decompressor. With gzip disabled, Kconfig had picked bzip2 for the
  initramfs. Unpacking 5 MB of bzip2 on Rocket takes hours of simulation, and in a
  non-preemptible SMP kernel the asynchronous unpack starves the threads the initcalls wait for.
  The initramfs is now uncompressed. Along the way the CLINT self-IPI path was verified on the
  RTL (`test_ipi`: taken in under 60 cycles, wakes WFI).
* The SiFive UART driver's probe resets the divisor to 115200 baud, which garbled every console
  byte after the hand-over from the SBI earlycon to `hvc0` (output became NUL/0xC0/0xFC). The
  console goes through SBI DBCN anyway, so the driver is left out (`CONFIG_SERIAL_SIFIVE=n`).
* Rocket has no `time` CSR, so every `rdtime` traps to OpenSBI for emulation. PC samples late in
  the boot land in `sbi_emulate_csr_read` and the console `putc` loop about as often as in the
  kernel. That is correct behaviour but costs simulation time; silicon should implement `time`
  (a CLINT shadow, as other cores do).
* CPython's `os.urandom` blocks in `getrandom()` until the kernel CRNG is seeded. On Spike the
  instruction-driven timer gives the jitter-entropy fallback nothing, so `import torch` hung; the device tree
  now carries an `rng-seed` in `/chosen`. Spike also writes `linux,initrd-start/end` as 32-bit cells,
  truncating an initrd above 4 GB; the runner re-emits them as 64-bit values.
* `libnpu` pins the process (`mlockall(MCL_CURRENT|MCL_FUTURE)`) before its first submit on riscv Linux,
  because the NPU cannot take page faults (`NPU_NO_MLOCK=1` opts out; QEMU linux-user sets it).
* **Copy-engine GATHER bug, found by running `npu-llm` on the RTL.** Two GATHERs in a row whose row counts
  are not a multiple of the 16-index beat (the LLM's embedding lookup, then its RoPE-table lookup): the second
  reused the first one's leftover indices (wrong rows) and never accepted its own index beat, so the DMA read
  never drained and the NPU hung. The engine now clears its index buffer per command. New unit cases
  (back-to-back, two-beat and int64 GATHERs) fail 3/5 before the fix and pass after. The Linux runs of `npu-llm`
  stalled on this hang; a PC + NPU-state sampler in the testbench (`npu/rtl/scripts/patch_sampler.py`) and the
  bare-metal build of `npu-llm` (minutes to the first NPU descriptor instead of a day of Linux boot) located it.
* tinyconfig drops `RISCV_ISA_FALLBACK`, which the legacy `riscv,isa` device-tree property needs,
  causing a panic.
* The NPU cannot demand-fault pages, so NPU-visible memory must be resident (`mlockall` /
  `MAP_POPULATE`). Unpinned `.data` produced NPU translation faults (status bit 2).

## 5. Software stack

* **PyTorch `npu` device** (`sw/torch_npu`, host emulation): all tested OpInfo entries pass in fp32
  (678 of 703; the rest have no CPU float32 kernel) and bf16 (552): 235 fully native, 118 mixed, the
  rest through the zero-copy CPU fallback, including sparse COO/CSR tensors on `npu`.
* **PyTorch on riscv64 Linux with the real Xnpu instructions** (`sw/qemu`): QEMU 11.1.2 linux-user
  is patched to execute custom-0 through the functional model. It runs Debian riscv64 PyTorch 2.12 +
  transformers, with `libnpu` and `torch_npu` compiled natively for riscv64.
  * 132/132 kernel tests pass. In fp16 `sub(alpha=3)` the PyTorch CPU kernel rounds `alpha·b` to half
    before subtracting, while the NPU evaluates in fp32 and rounds once. The harness now also accepts the
    op evaluated in fp32 for 16-bit dtypes; it previously counted this as the one failure.
  * 27/27 native kernels are bit-exact against host emulation.
  * Qwen3.5-0.8B greedy-decodes 32/32 tokens identical to host emulation in fp32, bf16 and W4A8.
    The W4A8 run executed 1.17M Xnpu instructions and 73k descriptors (6.5k GEMM, 60.6k VEC,
    6.1k COPY2D).
* **FPGA SoC, Qwen3.5 0.8B–9B (npu-llm, Linux, `socperf_v3`):** 20 runs (greedy, MTP k = 3 and a profiled
  greedy run per model, 4 KB- and 2 MB-mapped weights) all token-identical to host emulation, MTP step counts
  included; the fused-VXU DeltaNet mapping (`--gdn vxu`) too (`docs/results/fpga/v3_models/`).
* **SoC power from switching activity** (`docs/results/power/soc_v5_activity_power.json`): gate-level VCS simulation of the
  routed netlist (TSMC cell / SRAM models, flops and SRAMs initialised) gives a SAIF annotating 100 % of the nets (an RTL SAIF
  matched 4.8 %): 0.66 W at 1 GHz idle, 0.50 W of it the VXU register file read on every cycle (fixed in the RTL: VXU unit tests
  219/219). The gate-level simulation first failed to execute code (the third boot-ROM word arrived with bit 28
  cleared). Cause: the TSMC SRAM Verilog models keep stuck-at fault tables that `+vcs+initreg+random` filled with random
  addresses, so random bits of random words stuck at 0 / 1 on writes (the icache data macro stored 0x20451040 for
  0x30551073). With the tables cleared (`npu/syn/gls/mem_hold.sh`) the netlist boots and runs every bare-metal test,
  and that exposed a real netlist bug: **every NPU test failed** (COPY into CPU-dirty lines returned other lines'
  data, GEMM / VEC / MLP results wrong) because `mem_macros.py` put one-read/one-write memories on single-port macros
  that dropped a read when a write came in the same cycle. The mapping now follows the RTL memory model exactly
  (dual-port macros with a forwarding register, or flops), checked wrapper by wrapper against the Chipyard behavioural
  memories (`macro_tb_gen.py --ref`: 26/26 equivalent; the old mapping fails with thousands of errors), in P&R v8.
  **The v8 netlist (placed, before clock tree and routing) passes test_copy, test_gemm, test_vec and test_mlp at gate
  level** (`docs/results/gls/v8_compile.log`): results bit-exact and every cycle count identical to the RTL
  simulation of the same harness (gemv 19275, gemm 7738, MLP block 77985 cycles). test_hello / waitr / irqnpu / stream pass
  too, and **the bare-metal `npu-llm` runs the tiny Qwen3.5-architecture model (attention + 3 DeltaNet layers, q4
  weights, int8 KV) at gate level with the RTL's tokens (`73 489 503 405 782 509 490 889`), the RTL's NPU busy count
  (1,632,068 cycles) and the RTL's end time (6.5 M cycles; 4.6 h of simulation)**. VCS warned once of a possible
  zero-delay loop (`INFL_DELTA`, 11.94 ms) in the unit-delay-free netlist; it changed no result or cycle. Getting there took one
  more model fix: the dual-port SRAM models read or write only while an internal `clk_count` integer is 0, and initreg
  randomised it (the NPU tests hung with zero outputs). The models' previous-clock registers (`clk_latch`, `RCLKA/B`)
  had a milder form of the same trap (a gated macro's first clock edge lost). `mem_hold.sh` sets all of them, and the
  wrapper testbenches now pass 26/26 with random as well as zeroed initial state (random state is what exposed these).
  Equivalence of the whole routed netlist is not shown formally (no Formality licence); the gate-level runs of the
  bare-metal tests are the check.
* **NPU-active SoC power** (same file): the routed SoC's power is ~85 % SRAM macros, and a macro's power is set by how
  often it is enabled. The RTL SAIF of the NPU-active `test_mlp` window carries every memory wrapper's enable and write
  activity, and the wrapper paths are the macros' instance paths: `npu/syn/power/saif_mem_enables.py` extracts them,
  `mem_act_tcl.py` puts them on all 300 macros' CEB / WEB pins, and `pt_memact.tcl` reports power with the RTL SAIF on
  the logic. Result at 1 GHz: 0.86 W on the RTL before the VRF gating, **0.50 W** after it (VRF reads 100 % → 0–7 % of
  cycles; memory 0.64 → 0.29 W). Per macro access PrimeTime gives 8.6–8.9 pJ (GEMM A / B buffers), 13.2 pJ (DMA
  reorder buffer), 13.9 pJ (L2 banks), against the 11.7 pJ / 64 b datasheet read the energy model uses; a disabled
  macro still draws 0.37 mW (clock pin). The largest remaining item was the GEMM B buffers (96.5 mW): every MXU step
  read all A / SA / B / SB banks for 2–32 of their 64 bytes. Fixed (GEMM read gating, section 2): the model puts the
  cost of the earlier RTL at +21–28 % J/token single-stream (+8 % batched) on the chosen product designs. With the gating in the RTL the same window draws **0.442 W** (B buffers
  96.5 → 46.6 mW, enabled 17.5 → 3.9 % of cycles; RTL regression cycle counts unchanged). Most of the remaining SRAM power is clock-pin power of macros
  on cycles they are not accessed (all macros disabled: memory 0.145 of 0.230 W); a clock gate per macro bank
  (`mem_macros.py MEM_CLOCK_GATE=1`, wrapper testbenches 26/26 on the TSMC models) removes an estimated 129 mW → ~0.31 W,
  in P&R v8 (with the one-read/one-write memories corrected, below). The logic
  share (0.21 W) rests on a partial annotation (RTL names match ~5 % of nets; registers 24 %).
  **Measured on P&R v8** (`docs/results/pnr/soc_linux_v8.json`): a gate-level SAIF of the same window (VCS on v8's
  netlist, 92 % of nets annotated from the file) gives **0.251 W** at 1 GHz, SRAM macros **31 mW** (the per-bank clock
  gates remove the disabled macros' clock-pin power), clock network 72 mW, registers 60 mW, logic 88 mW. v8 does not
  close timing (reg→reg WNS −1.13 ns, hold −0.95 ns): the DMA reorder buffers, now flops, ended routing with 2.8 ns
  transitions on their gated clocks (1.3 ns of skew; the flow set no transition limit).
  **P&R v9** (`docs/results/pnr/soc_linux_v9.json`) resumes v8's compile with transition limits (clock 0.15 ns): the
  tree is repaired (insertion 0.65–1.34 ns, no transition over 0.62 ns), reg→reg WNS −0.16 ns / hold −0.11 ns, and
  the same SAIF gives **0.245 W** (SRAM 31 mW, clock 70 mW, DMA reorder buffers 31 mW). Every remaining setup
  violator is in the vector unit: the dual-port VRF macros' 0.74 ns read fed the store FIFO's SRAM, the reduction
  tree's recoding and the SEG32MAX `fmax` tree in the same cycle. The RTL now registers each first (commit 60bb6f3;
  VXU unit tests 219/219, SoC RTL tests and tiny-LLM tokens identical at +0.09 % NPU cycles,
  `docs/results/rtl_v10_vxu_pipeline.log`), and P&R v10 runs it with transition limits and useful-skew optimization.
  A PrimeTime ECO on v9 fixed hold but its unplaced setup sizing made route_eco detour (WNS −1.06 ns); rejected,
  ECOs are now hold-only.
  **P&R v10** (`docs/results/pnr/soc_linux_v10.json`, a fresh 16 h run with transition limits and useful skew): no
  route DRCs; NPU-active power with v10's own gate-level SAIF **0.214 W** (−12.6 %; clock 71 mW, SRAM 30 mW); gate-level
  simulation of the compiled netlist PASS (test_mlp, copy, gemm, vec, stream; tiny-LLM tokens identical). Timing is
  not closed: reg→reg WNS −0.26 ns (612 endpoints), hold −0.16 ns, ports against a 0.85 ns partner latency
  in→reg −0.28 ns. Every reg→reg violator starts at a dual-port VRF macro (0.73 ns clock-to-Q) and ends at the ALU
  operand registers or the special unit's buffer: with the store / reduction paths registered, what is left is the
  wire from the 16 banks' macros plus the 16:1 bank and bypass select. The RTL now registers each bank's output next
  to its macro (an SR stage; producer write-back and operand select move together, so the issue spacing and the
  S6 / S7 bypasses are unchanged; END waits for SR to drain because it switches the row scalars).
  A hold-only PrimeTime ECO on the routed v10 (345 changes, route_eco, no DRCs) brings hold from −0.16 ns (253
  endpoints) to −0.02 ns (4) at unchanged setup and power: the flow for v12.
  **P&R v11** (`docs/results/pnr/soc_linux_v11.json`: v10 + the GEMM K split and DMA read-path rounds 1–4, without
  the SR stage): PrimeTime reg→reg WNS −0.26 → −0.15 ns (827 endpoints, every one still in the VXU: the special unit's
  accumulator and buffer, the ALU operand registers, the VRF banks), standard-cell area +1.2 %, vectorless power
  0.209 W. The new DMA and GEMM logic adds no failing path.
  **P&R v12** (`docs/results/pnr/soc_linux_v12.json`: v11 + the VXU SR stage): the VXU paths are gone. PrimeTime
  reg→reg WNS **−0.04 ns**, TNS −0.67 ns, 95 endpoints (v10 −0.26 / −55.9 / 612, v11 −0.15 / −42.9 / 827); the worst
  is one DMA flag register fanning out to a 512-bit skid queue (−0.04 ns, now replicated per 64 bits for v14), every
  other endpoint −0.01 ns or better. Gate-level simulation of the v12 netlist: vec, copy, gemm, stream and the
  test_mlp SAIF window and the tiny LLM (tokens identical to RTL) PASS. PrimeTime with a 0.85 ns partner latency on
  the ports: in→reg met, reg→out −0.22 ns (133 endpoints); NPU-active power from the netlist's gate-level SAIF
  0.2105 W at 1 GHz (memories 30 mW, clock 73 mW). The hold-only ECO (847 changes, route_eco, no DRCs) closes hold
  (−0.31 → −0.01 ns) but takes reg→reg from −0.04 to −0.35 ns: PrimeTime, placing without physical data, put hold
  buffers on the DMA reorder-buffer read into the skid queue, which route_eco's detours made setup-critical. v12
  without the ECO is the better netlist. The cause: FC's concurrent clock/data optimisation removed the CTS repeaters
  under a clock gate, so the gate drives the 512-bit skid queue's flops through 0.5 ns of wire; FC sees the same
  −0.33 ns hold. A placement-aware ECO (PrimeTime reads FC's design library, buffers on free sites next to their pins,
  0.05 ns setup margin): setup −0.04 → −0.08 ns (115 endpoints), hold −0.31 → −0.15 ns (40), no DRCs, power
  unchanged; a second pass from that block closes hold (−0.01 ns, 3 endpoints) at the same setup and power (6 route
  DRCs). Two placement-aware passes are the sign-off flow for v14.
  **P&R v14** (`docs/results/pnr/soc_linux_v14.json`: v12 + the GEMM epilogue's A prefetch and cross-batch prefetch +
  the DMA flag replicated per 64 bits; a fresh 16 h run): PrimeTime reg→reg WNS **−0.02 ns** (171 endpoints; the worst
  now the VXU special unit's reduction stack, the DMA flag gone), reg→out −0.05 ns with the 0.85 ns partner latency
  (v12 −0.22), cell area 4.446 mm² (−0.06 %), vectorless power 0.193 W.  Hold −0.38 ns (697 endpoints) before the
  ECO; the two placement-aware passes (3,206 + ~400 hold buffers) close it to −0.02 ns (35) at −0.10 ns reg→reg
  setup (216; the DMA reorder-buffer reads again, as on v12 after its ECOs), 6 route DRCs, power unchanged.
  Gate-level simulation of the signed-off netlist (after both ECOs, zero delay): copy, gemm, vec and stream PASS,
  the tiny LLM's tokens identical to RTL (v14's RTL predates A_KM, which the v16 P&R carries).
  **P&R v16** (`docs/results/pnr/soc_linux_v16.json`: v14 + A_KM, the VXU row offsets and the GEMM column-group
  skipping, FC's concurrent clock / data optimisation off, 17 h): the hold problem of v10–v14 is gone.  PrimeTime
  hold 2 endpoints at −0.00 ns (v14: 697 at −0.38 ns), closed by a 13-line placement-aware ECO (v14: ~4,500 changes in
  two passes; a second pass here finds nothing), so sign-off keeps reg→reg setup at **−0.02 ns** (156 endpoints, the
  VXU special unit), against −0.10 ns on v14 after its ECOs; 1 route DRC, vectorless power 0.189 W.  CCD's useful skew
  bought nothing: reg→reg before any ECO is −0.02 ns with or without it.  Cell area +0.7 %: A_KM's byte-masked A-bank
  writes do not fit the masked-write-less dual-port SRAM macro, so one 64 × 512 bank moved to flops (+33 k).
  At 980 MHz (1.02 ns) the same netlist has reg→reg −0.00 ns (4 endpoints, TNS −0.01 ns) and no hold violations; the
  failing endpoints at 1 GHz are spread over the VXU, the GEMM epilogue and the Rocket FPU, no single RTL path.
  Gate-level simulation of the signed-off netlist (zero delay): copy, gemm, vec, stream and test_akm PASS, the tiny
  LLM's tokens identical to RTL.
* **FPGA SoC with the VRF read gating (`socperf_v6`):** bare-metal regression PASS (tiny Qwen3.5 tokens identical),
  stream unchanged, Qwen3.5-0.8B greedy / MTP / profiled runs on Linux generate text identical to `socperf_v5` with
  NPU busy cycles within 0.14 % (`docs/results/fpga/v6/`, `docs/fpga.md`).
* **FPGA SoC with the GEMM operand-buffer read gating (`socperf_v7`):** regression PASS, stream unchanged, Qwen3.5-0.8B
  greedy / MTP / profiled runs generate text identical to `socperf_v6`, NPU busy cycles within 0.03 %
  (`docs/results/fpga/v7/`, `docs/fpga.md`).
* **Gemma-4-12B on the FPGA SoC** (Q4 + Q8 head, embedding from the head, 7.24 GB): 32 + 8 generated tokens
  identical to host emulation (`docs/results/fpga/v4_models/gemma12b.log`).
* **PyTorch on the FPGA SoC (real NPU, `socperf_v3`, Debian riscv64 PyTorch 2.12 + transformers 5.19):**
  27/27 kernels bit-exact against host emulation, 24/24 single ops identical, torch_npu kernel tests 131/133
  (the two host-only checks fixed), and Qwen3.5-0.8B W4A8 greedy generation 8/8 tokens identical to host
  emulation and the CPU W4A8 reference (`docs/results/fpga/torch_fpga_v3_e2e2.log`).
* **End to end, Qwen3.5-0.8B (host emulation):**
  * fp32 tokens identical to CPU (32/32);
  * W4A8 identical to the CPU reference of the same quantised model (32/32);
  * bf16 diverges only at a one-ulp top-2 tie.
