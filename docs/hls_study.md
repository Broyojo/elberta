# MXU lane: Catapult HLS cross-check

The lab's flow is SystemC/C++ → Catapult HLS → RTL → synthesis. We used it to build an
independent implementation of the NPU's MXU lane slice, the critical arithmetic block that
dominates NPU area. We then used that implementation to validate the area and energy constants
of the cost model.

## Design (`npu/hls/mxu_lane`)

An 8-lane slice computes, every cycle:

```
dot_l = Σ_{k<32} a_k · b_{l,k}       (INT8 × INT4, exact)
s_l   = fp32(sa · sb_l)
acc_l = fma(float(dot_l), s_l, acc_l)
```

This is exactly the Xnpu block-scaled accumulation (`npu_isa.h`, GEMM section). The C++ uses
`ac_int` and `ac_std_float<32,8>::fma<AC_RND_CONV, false>`, round-to-nearest-even with
subnormals. The C++ testbench checks 2000 random vectors × 8 lanes against `std::fma` and is
**bit-exact**.

## Results (TSMC 28HPC+, RVT, TT 0.9 V, 1 GHz)

| flow | latency / II | area | timing | power |
|---|---|---|---|---|
| Catapult 2024.1 estimate (TN28 component library) | 5 / 1 | 77,035 (score) | met, +0.03 ns | – |
| Catapult RTL → Design Compiler (`compile_ultra -retime`) | 5 / 1 | **61,068 µm²** (comb 54,486 + seq 6,582), 82k cells | met (0 slack), 34 logic levels | 46.6 mW dynamic (default activity), 0.25 mW leakage |
| Model estimate before synthesis | – | 60,480 µm² (8 × 7,560) | – | – |

* **Area per lane: 7,633 µm²** (32 MACs, scale multiply and FP32 FMA), about 238 µm² per MAC
  including the per-block floating-point accumulate.
* The pre-synthesis model was within 1 %.
* At N6 (logic area scale 0.155) a lane is about 1,180 µm². A 4,096-lane, 131k-MAC product MXU
  is about 4.8 mm² of logic.
* **Energy:** about 0.18 pJ per MAC at default switching activity, including the FP32 block
  accumulate amortised over 32 MACs.

## Against the Chisel GEMM engine

The full Chisel GEMM engine (MXU 2×4 = 8 lanes, with the B prefetcher, A buffer control, DMA
address generation and the pipelined epilogue) was synthesised with the same libraries, with
clock gating, and annotated with switching activity from RTL simulation of a decode GEMV and a
prefill GEMM (`model/silicon.py`, `docs/results/syn_results.json`):

* Power goes from 85 mW in GEMV (50 MACs/cycle) to 126 mW in prefill (199 MACs/cycle). That is
  **0.27 pJ per marginal MAC**, all-inclusive, against 0.18 for the bare HLS slice at default
  activity, plus about 72 mW of fixed engine power at 8 lanes. (The earlier netlist, before the
  explicit FP pipelining, measured 84 → 131 mW, i.e. 0.32 pJ/MAC and 68 mW.) A product MXU amortises the fixed
  part over thousands of lanes.
* Per lane, the FP path of the Chisel MXU (HardFloat FMA, int→float conversion, scale multiply)
  draws about 5.9 mW in prefill; the FMA alone is about 4.6 mW. The HLS figure uses default
  switching activity and the Chisel one uses recorded traffic, so they bracket the lane energy
  rather than compare FMA designs. The cost model uses the marginal energy per MAC (0.32 pJ for
  the earlier netlist, 0.27 pJ for the current one).
* Timing: the HLS slice meets 1 GHz with a 5-stage pipeline. The earlier Chisel engine reached
  −0.21 ns without retiming (about 820 MHz): its FMA registers trailed the logic, so the whole FMA
  sat in one cycle. The current engine cuts each FMA at HardFloat's internal boundaries
  (pre-multiply | multiply-add | post-multiply | round, `MxuFp.fmaP`) and gives the block-scale
  product its own stage. It meets 1 GHz in a single pass (0.93 ns critical path, clock-gated,
  265k µm² against 274k), and the pipeline registers load only on valid data, which cuts the
  marginal energy by 14 %. Synthesis
  first exposed two real long paths in the Chisel RTL: DMA address arithmetic with 32×32
  multipliers, and a three-operation FP epilogue. Both are now pipelined; see
  `docs/verification.md`.

## Takeaways

* The block-scaled INT8×INT4 lane fits at 1 GHz in 28 nm with a 5-stage pipeline, matching the
  `fmaLat=4` interleave plus operand staging in the Chisel MXU.
* With block scaling, the FP32 FMA is amortised over 32 MACs, so it costs about 56 % of lane
  area (4.3k of 7.6k µm²) but only about 1/32 of the operations. Doubling the block length would
  roughly halve that overhead, but would break compatibility with Q4_0 / MXFP4-style 32-element
  formats and with QAT checkpoints, so the ISA keeps 32.
* MAC area is cheap relative to the memory system. At N6 the entire NPU datapath is a few mm²
  next to about 30 mm² of 256-bit LPDDR5X PHY. This is why the DSE pushes for generous compute:
  it buys speculative-decoding and batching headroom almost for free.
