# Cost, energy and performance model

Code: `model/` (`workloads.py`, `hw.py`, `dse.py`, `compare.py`, `plots.py`).
Sourced inputs: `docs/research/cost_energy_inputs.md`.
Calibration from our own RTL and physical design: `npu/syn/`, `npu/rtl/unit`, SoC tests.

## 1. Metric

For a device with capital cost `C`, lifetime `L` (3 years), utilisation `u` (default 50 %, i.e.
an always-on agent appliance busy half the time), electricity price `p` ($0.182/kWh, EIA 2026),
a decode step taking time `t` and energy `E` that yields `n` accepted tokens:

```
$/token = ( C / (L·u) · t  +  E · p ) / n
J/token = E / n          (dynamic + static + DRAM, whole SoC + memory)
```

* **Latency axis.** Tokens/s seen by one agent stream, `n / (B·t)`.
* **Throughput axis.** Aggregate tokens/s across all `B` streams, `n / t`.
* **Per task.** `$/task` is the same expression integrated over an agentic episode: a 6k-token
  cached system/tool prompt, then 15 turns of 800 tokens of tool output in (prefill) and 250
  tokens of reasoning plus call out (decode). The context reaches 21.75k tokens by the last turn.
  Until the sequencer split GEMMs longer than the A buffer (`docs/results/ksplit.log`), a single P·V
  descriptor over the KV length stopped at 16k tokens with an int8 KV cache. The hardware therefore
  could not run the last third of the episode the model prices. The run is now checked on host
  emulation at 21k tokens, where the 16 KB and 64 KB A buffers give identical tokens.

## 2. Workload model (`workloads.py`)

The workload model is generated from the Hugging Face configs of the target models:

| model | type | notes |
|---|---|---|
| Qwen3.5-9B / 4B / 2B | hybrid: 3 Gated-DeltaNet layers + 1 gated full-attention layer | MTP head, 248k vocab |
| Gemma-4-12B / E4B | 5:1 sliding/global attention | k=v on global layers, per-layer embeddings |
| Qwen3-8B | dense | baseline |
| Qwen3.5-35B-A3B | MoE | – |

For one forward step of `T` tokens × `B` sequences at context `L`, the model produces:

| op | DRAM bytes | compute |
|---|---|---|
| linear layers | weights at 4.5 bits/weight (Q4, block 32, fp16 scale), streamed once per step | INT MACs; prefill re-streams once per resident activation block |
| full / sliding attention | INT8 KV with per-32 fp16 scales (1.0625 B/elem), or INT4 (0.5625 B/elem); window-limited for sliding layers | QK and PV MACs (G query heads per KV head as MXU rows); 27.8 VXU lane-ops per score (two-pass decode softmax on the EXP2 uop + P′ quantisation with f32 block scales) |
| Gated DeltaNet | fp32 state read + write per step | 3·dk·dv FP32 MACs per head per token on the MXU FP mode; gating/conv/norm on the VXU |
| elementwise | – | VXU lane-ops counted from the actual microprograms: RMSNorm 30, residual 7, Q8 quantise 24, SwiGLU 32 per element |
| LM head | 248k × h at Q4 | truncated 32k-vocab head for MTP drafts |

* **Speculative decoding.** The model runs `k` MTP drafts plus a `k+1`-token verify. Expected
  accepted tokens are `(1−α^(k+1))/(1−α)`, with α measured on the NPU numerics (see `eval/`).
* **Capacity constraint.** Weights + KV(8k ctx)·B + DeltaNet state + 2.5 GB OS/apps must fit.

## 3. Hardware model (`hw.py`)

### 3.1 Time per op

| op | time |
|---|---|
| GEMM | `max(MXU cycles / (f · eff_mxu), bytes / (BW · eff_dram)) + descriptor overhead` |
| VEC | `lane-ops / (vlanes · f) · 1.3` |
| attention, DeltaNet | sum of the MXU and VXU parts, bounded below by their memory time |

MXU cycles are the exact tiling of the RTL: one (mt × nt) sub-tile × one 32-element K block per
cycle.

| calibration constant | value | source |
|---|---|---|
| `eff_dram` | 0.88 | RTL: a GEMV weight stream reaches 88–91 % of the available bandwidth when not latency-bound (unit TB `+bw=0.5`) and 91 % of the system bus in the full SoC |
| `eff_mxu` | 0.78 | RTL: 71–81 % MXU utilisation on prefill-shaped W4A8 GEMMs (16×512×2048, 32×256×2048, 64×256×1024) |
| VXU overhead | 1.3 | RTL: VXU cycle counts against ideal lane throughput (silu, softmax, rmsnorm at vlanes 8–64) |
| descriptor overhead | 900 ns | SoC RTL: whole-MLP-block command buffer measured 49.0k cycles vs 42.0k predicted without fixed costs → ≈1.2–1.4k cycles per descriptor (descriptor + microprogram fetch, prefetch fill, GEMM drain/epilogue; the v1 frontend does not overlap them) |
| DeltaNet state GEMM per (sequence, head) | FP32 compute × 1.2 + 4.27 × latency per column group | RTL unit testbench (`gen_tests.py chunk`, 64 pairs, latency 150): the state product [W ; q e^cum] S costs 1,258 cycles per pair on a 16 × 32 tile against 614 of compute, 2,497 on 8 × 16 against 1,229: the state's B stream and the column group's fill do not overlap a pair's compute. The update's epilogue model (old C read + write) is within 7 % of the same runs (1,649 / 2,600) |

### 3.2 Design rules learned from the RTL

* **DMA in-flight buffering ≥ bandwidth × DRAM latency** for the weight stream. Otherwise the
  GEMV is latency-bound: with 16 requests of 512 B and 100-cycle latency, the stream saturates
  at about 80 B/cycle. The model adds `peak_BW/f × 150 cycles × 1.5` of SRAM to the NPU control
  area.
* **VXU width matters for batched / speculative decode.** Elementwise and softmax work scales
  with T·B while weight streaming does not. 64 lanes made attention and elementwise ops 40–50 %
  of a B=16 step; 256–512 lanes remove that.
* **Gated-DeltaNet recurrences belong on the MXU FP32 mode.** Elementwise microcode costs about
  6 ms/token for Qwen3.5-9B; the MXU costs about 0.06 ms.

### 3.3 Area (28 nm, scaled to other nodes)

* Per-MAC, per-FMA-lane and per-VXU-lane area and energy come from Design Compiler synthesis of
  the Chisel engines on TSMC 28HPC+ (tcbn28hpcplusbwp30p140, TT 0.9 V, 1 GHz). See `npu/syn/out`
  and `model/calib.json`.
* SRAM uses TSMC 28HPC+ macro data (extracted with `npu/syn/sram/extract_sram.py`; the per-macro data is foundry-confidential and not in the repo): the 4K×64 dense macro is
  0.241 µm²/bit (≈4.1 Mb/mm²) at 11.7 pJ per 64-bit read.
* Node scaling (`model/hw.py`). N6 logic and SRAM are measured: the same RTL synthesised with TSMC N7
  cells (SVT, TT 0.75 V; energy at LVT 0.85 V for the 1.45 GHz clock) and N7 SRAM macro data. N12 sits between
  28 nm and N7; N4/N3 use published ratios to N7.

| node | logic area | energy / op | SRAM density | clock |
|---|---|---|---|---|
| N28 | 1.0 | 1.0 | 4.1 Mb/mm² | 1.0 GHz |
| N12 | 0.42 | 0.60 | 8.5 Mb/mm² | 1.3 GHz |
| N6 | 0.144 (measured) | 0.54 (measured, LVT) | 24.7 Mb/mm² | 1.45 GHz |
| N4 | 0.10 | 0.38 | 30 Mb/mm² | 1.7 GHz |
| N3 | 0.075 | 0.31 | 31 Mb/mm² | 1.9 GHz |

* Engine-local memories are costed at dense-macro density. About a third of the GEMM engine's bits are
  in very small arrays (ByteBank lanes of 32 × 8 bits with two write ports, 8 × 512 scale buffers) that a
  real design builds as register files or latch arrays, at several times the area per bit. In the headline
  design (N4, three tiles) the engine-local memory is the tiles' scratchpads (3 × 4 MB, 3.7 mm² of 48 mm²), so even
  5× the area for that third adds about 5 mm² (about $1.5 of the $334 BOM). The die is set by the LPDDR5X PHY
  (26 mm²) and the three MXUs (4.9 mm²).
* NPU memory ports: one DMA port sustains 64 B/cycle × 0.83 in RTL, so a design gets
  ⌈peak bandwidth / (64 B × f × 0.83)⌉ ports, each beyond the first charged a frontend/DMA/TLB (0.25 mm² at
  28 nm × the P&R factor). Each port is an NPU tile (the RTL's multi-tile NPUs, `NpuQuadPerf64Config`, npu-llm
  `--tiles`): its own mt × nt × kt MXU, A buffer (the scratchpad), epilogue ring and engines, so the design's MXU,
  scratchpad and ring area are those of one tile × the tile count; a step runs tensor-parallel (GEMMs split by
  columns, the DeltaNet state work by (sequence, head) pairs). Until October 28 the model divided the state work
  by the port count but charged one MXU's area.
* LPDDR5X PHY + controller: 7.5 mm² per 64 bits at N6, 6.5 at N4, 9.5 at N28 (PHYs barely
  shrink).

### 3.4 Cost

| item | value |
|---|---|
| die cost | wafer price / (gross dies × negative-binomial yield (α=3) × 0.97); wafers: N28 $3.0k, N12 $5.5k, N6 $9.5k, N4 $19.4k; D0 0.06–0.10 /cm² |
| package + test | $4.5 + $4 × (bus bits / 256): $8.5 at 256 bit, $12.5 at 512 bit |
| board (PCB, PMIC, flash, Wi-Fi, connectors) | $30 + $10 × (bus bits / 256): $40 at 256 bit, $50 at 512 bit |
| DRAM | **$15/GB** (LPDDR5X Q4-2026 contract estimate; sensitivity $10–22) |
| NRE | $15M (N28), $25M (N12), $50M (N6), $90M (N4), amortised over 1M units |
| retail price for competitor comparisons | BOM × 1.5 |

### 3.5 Energy

| component | energy |
|---|---|
| DRAM | 5 pJ/bit total (LPDDR5X core + I/O + PHY + controller) |
| on-chip SRAM | 0.18 pJ/bit (28 nm macro data), node-scaled: one write and one read of every byte moved, except GEMM operands, charged as the 64-byte buffer words the MXU reads per step (the gated RTL: active row tile / column group, rows below M, a new word only when it changes). PrimeTime on the routed SoC with RTL macro activity: 8.6–13.9 pJ per macro access, i.e. the datasheet price holds |
| SRAM clock pins | 0.37 mW per disabled 28 nm macro at 1 GHz (PrimeTime), one macro per 32 KB, node-scaled, in static power |
| MACs, FMAs, VXU lane-ops | from synthesis (`report_power` with SAIF activity of RTL simulation), node-scaled |
| clock tree | 30 mW per mm² of logic block per GHz (PrimeTime, gate-level SAIF of the routed SoC), node-scaled |
| static | leakage from synthesis + DRAM self-refresh 12 mW/GB + 0.3 W always-on/PMIC losses; CPU cluster 0.5 × 120 mW per core while orchestrating |

### 3.6 Design space (`dse.py`, `study.py`)

| parameter | values |
|---|---|
| node | N28, N12, N6, N4 at 1.0, 1.4, 1.8, 2.0 GHz |
| MXU (token rows × columns × K per cycle) | 8×16×32, 16×16×32, 16×32×32, 16×32×64, 32×32×64, 32×64×64, 64×64×64 |
| VXU lanes | 64, 128, 256, 512, 768, 1024, built as engines of at most 64 lanes per tile, rounded up |
| scratchpad | 1, 2, 4 MB: the GEMM engine's A buffer, mres × mt rows of 16 KB, so it sets the resident token rows (mres = 1 MB-units × 64 / mt, at least 2; RTL unit tests bit-exact at mres 2, 4, 8) and the old-C ring (MR × NG fp32, costed at twice SRAM area) |
| memory | 64-, 128-, 256-, 384-, 512-bit LPDDR5X-8533 or -9600; the smallest of 1.5/2/3/4 GB per 32 bits that holds weights, 8k-context KV per stream, recurrent state and 2.5 GB for the OS |
| operating point | 1, 2, 4, 8, 16, 24, 32, 48 concurrent streams; 0–7 draft tokens |

Designs whose sustained power (MXU at its INT8 rate, DRAM at full bandwidth, leakage, CPU)
exceeds 25 W are excluded: a quiet, fanless desktop box. `study.py` then picks:

* **one agent, fastest:** batch 1, within 3 % of the highest single-stream speed, cheapest of those;
* **one agent, ≥60 tok/s:** cheapest batch-1 point at 60 tok/s or more;
* **many agents:** cheapest point that still gives every agent 60 (or 30) tok/s.

## 4. Model validation against RTL

| case | config | measured (RTL) | model | error |
|---|---|---|---|---|
| MLP block (6 descriptors, T=4, H=256, I=512) | NpuRocketConfig | 49,030 cycles; 51,428 with the pipelined GEMM address/epilogue (timing fixes); 165,888 VXU lane-ops | 41,999 cycles before the descriptor-overhead calibration; 169,984 lane-ops | −14 % / −18 % cycles (absorbed into the overhead constant, now 1.2 µs); +2.5 % lane-ops |
| GEMV 1×256×1024 W4A8 | NpuPerfConfig | 29.1 B/cycle | 0.88 × 32 = 28.2 B/cycle | −3 % |
| GEMM 16×512×2048 W4A8 | unit TB (4,8,4), bw 4 | 827 MACs/cycle | 0.78 × 1024 = 799 | −3 % |
| Whole LLM decode step: tiny Qwen3.5 (3 Gated DeltaNet + 1 gated-attention layer, H=128, W4A8), 93 descriptors (25 GEMM, 55 VEC, 6 copy/gather, 7 P-register) | NpuLinuxConfig RTL, bare-metal `npu-llm` | 296.8k cycles per decode step (mean of 7) | 290.5k (per-descriptor model with the calibrated constants above, not refitted: VEC 208k, GEMM 74k, copy 9k) | −2 % |
| Qwen3.5-9B decode step (ctx 30, W4A8, int8 KV, Q8 LM head) | `sw/npu_llm` trace of the real descriptor stream (736 descriptors) | 5,213 MB DRAM; 156.2M VXU lane-ops; 7.94G INT MACs | 5,225 MB; 153.9M; 7.94G | +0.2 %; −1.5 %; exact |

The lane-op constants come from those traces:

* decode softmax with P′ quantisation: 27.8 per score (45.6 before the EXP2 uop, 111 before the
  two-pass rewrite; the EXP2 change measured −39 % on the 0.8B decode stream at 1.1k context);
* fused RMSNorm+Q8 31.2 and attention-output Q8 22.1 per element;
* fused SwiGLU+Q8 33.0 per element (49.0 before EXP2, −33 % measured);
* Gated-DeltaNet decode step: 309 per head × (dk + dv), with the state read twice and written once. The
  per-head decay is folded into the two state GEMMs as α and β; before that a separate VXU pass made it
  615 and 3 reads + 2 writes (0.8B decode step: VXU lane-ops 58.5M → 32.0M, DRAM 650 → 612 MB; MTP
  fix-up 24.8M → 1.0M lane-ops).

The LM head is Q4 (GPTQ) for Qwen3.5-9B and Q8 elsewhere, as validated in the engine. Attention GEMMs use the MXU rows the engine issues: in decode the
G query heads of a KV head form one GEMM (G of `mt` rows); in verify QK has T rows per head and P·V G rows
per verify row.

## 5. Validity and limits

* The model is calibrated against our own RTL in the small simulation configurations (32 B/cycle
  system bus). Extrapolating to the product configuration (≈270 GB/s) relies on two things. First, the
  "in-flight buffer ≥ BW×latency" rule, a parameter of the same RTL (`dmaReadSlots`). Second, a memory path
  of that width: today's NPU DMA is one TileLink client with 64-byte beats behind the RoCC tile's port, so a
  single weight stream tops out at 64 B/cycle (≈85–95 GB/s at 1.3–1.45 GHz). The product needs about four
  line-interleaved 64 B/cycle ports (or 256-byte beats) into an L2 with as many banks. Measured per port
  (`NpuPerf64Config`, 64-byte system bus): an L2-resident W4A8 GEMV streams 52.9 B/cycle including startup
  (83 % of the port), so four ports would cover the product's bandwidth. Two NPU tiles, each with its own master port
  (`NpuDualPerf64Config`, `test_mcbw`), stream 101.1 B/cycle together against 53.1 for one alone (95 % of
  linear), and four tiles (`NpuQuadPerf64Config`) 166.3 B/cycle (78 %; all four read the same weights in the
  same order, so they meet in the same L2 bank, which a tensor-parallel split would not). That is about
  240 GB/s at 1.45 GHz, so bandwidth scales with ports through the shared L2 banks. Split as a
  tensor-parallel GEMV (`test_tpbw`, each NPU streams its own columns, 8 descriptors per command buffer):
  54.3 B/cycle on one NPU, 96.3 on two, 148.9 on four, bit-exact; the four-way split is limited by the fixed
  per-descriptor cost against 32 KB slices, which decode-sized matrices (tens of MB) amortise. A whole decode
  step runs tensor-parallel across NPU tiles with the CPU out of the loop: the `WAITR` descriptor (wait until a
  memory word reaches a P-register value) pairs with `STORER` into tile barriers, and `npu-llm --tiles T` splits
  every captured graph per tile (GEMMs by columns or heads, row-local VEC ops by rows; logits bit-identical to one
  tile). On the RTL (`test_tpsync`, `NpuDualPerf64Config`) two tiles run four two-layer steps (W4A8 GEMV, then an
  FP32 GEMV that needs all of its input) in 6,211 cycles per step against 11,476 on one tile, and four tiles
  (`NpuQuadPerf64Config`) in 3,743, bit-exact: about 240 cycles per barrier with two tiles and 436 with four. The
  model therefore treats the ⌈bandwidth / port⌉ ports as that many tiles: two barriers per split op and four per
  attention / DeltaNet op at 45 + 98 × tiles cycles each (`tp_barrier_*`), and VEC ops with fewer rows than tiles
  run on one tile's share of the lanes. On the headline SoC (5 tiles) that costs 0.4 % of the multi-agent
  throughput and 0.8 % of the single-agent speed at k = 5 (Qwen3.5-9B decode: 712 descriptors, 386 barriers per
  step at T = 4). On the RTL the native engine with 1, 2 and 4 tiles gives identical tokens on a tiny Qwen3.5
  (6.9 MB per token) but no speedup, at 494k / 495k / 521k cycles per step. The simulated DRAM is the cap there: from cold
  DRAM one NPU streams 24.2 B/cycle, two together 27.8 and four 29.4 (`test_tpcold*`). The model with that shared bandwidth
  predicts 454k / 419k /
  423k, which agrees within 8–19 %. Tiles add bandwidth only when the memory system has more than one port's
  worth, as the product's LPDDR5X does. A single NPU with several line-interleaved ports
  is the alternative, not implemented.
* Competitor numbers are measured llama.cpp / vendor decode rates rescaled to 4.46 GB/token by
  bandwidth (decode is bandwidth-bound). They are shown without speculative decoding, which
  several of those stacks also support.
* INT4 KV (Hadamard-rotated) measured on long contexts (2.2–2.3k decode positions, W4A8 weights, top-1 vs fp32):
  Qwen3.5-9B 84.9 → 84.5 %, 0.8B 78.7 → 77.8 %, Gemma 4 E4B 73.7 → 70.7 % (RTN weights); with the deployed GPTQ
  weights and Q4 head the 9B goes 87.6 → 86.0 % (perplexity +6.0 → +7.4 % over fp32). It is shown as a study
  sensitivity (−5 % $/Mtok at the multi-agent point), not in the headline.
* LM head. A Q4 head cuts about 0.5 of the 9B's 5.2 GB per decode token (−10 %). The engine now deploys
  the evaluation's GPTQ weights (`npu-llm-convert --q4-gptq`). With the GPTQ Q4 head the 9B keeps 87.6 % top-1,
  mean KL 0.075 and perplexity +6.0 % over fp32 across 2.2k long-context decode positions. The Q8 head gives
  88.5 %, 0.072 and +5.8 %, and the previous RTN weights with a Q8 head 84.9 %, 0.120 and +10.2 %. So the 9B
  headline uses the Q4 head (`dse.HEADFMT`), and other models keep Q8 until measured. Earlier
  evaluation-only numbers: a Q4 head
  with round-to-nearest it costs the 0.8B model 2 points of perplexity and 3.4 points of top-1. With GPTQ for
  the head (and the tied embedding) the 0.8B's perplexity matches the Q8 head (+3.97 % vs +4.08 % over fp32)
  while KLD (0.036 vs 0.028) and top-1 (89.0 vs 90.6 %) stay a little worse. On the 9B (untied head) a GPTQ Q4
  head gives perplexity +2.57 % over fp32 (Q8 head +2.46 %, RTN Q4 +3.10 %), KLD 0.044 (0.042 / 0.048) and
  top-1 92.2 % (93.0 / 91.1 %) on Wikitext-2: a small quality cost for 10 % less decode traffic, shown as a
  now the 9B default. MTP acceptance was measured with the Q8 head. A bf16 Gated-DeltaNet state would halve the remaining state traffic (study
  sensitivity: −3 % $/Mtok) but accumulates rounding over long contexts.
* The Gated-DeltaNet rank-1 state update (S = g·S + kδᵀ, K = 1) is bound by the GEMM epilogue (16 FP32
  columns per cycle, an old-C read per row) rather than by the MXU or DRAM. The model charges it as
  state elements / (16 × tiles) cycles (`epi_cols`): on one tile that is the binding term (−1.5 % multi-agent
  throughput for the 9B), but tiles split the heads, each with its own epilogue, so on the 5-tile headline SoC
  it is below the state's DRAM time.
* DRAM pricing in late 2026 is unusually volatile, and it dominates the BOM. The conclusions
  (wide bus, minimum capacity) strengthen as DRAM gets more expensive.

## 6. Where the headline step goes, and the next levers

Qwen3.5-9B on the headline SoC (N4 at 1.7 GHz, three tiles of a 16×32×32 MXU with 2 MB scratchpad, four 64-lane VXU
engines per tile, 256-bit LPDDR5X-9600), 32 agents, INT4 KV, MTP with 3 drafts at 8k context (drafts attending to the
last 2,048 positions): about 68.6 ms per step for 96 tokens.  The DeltaNet layers 38 % (1.09 ms per layer: their VXU ops
0.44 ms, bound by the bytes they request -- 10.3 KB per (sequence, head) pair plus 26.3 KB per row; the chunk's T × T factors, bound by
rows; the state update, folded every other step (`--dn-lazy`); the state GEMM; the chunk's two batched GEMMs, the dot
products over 4 pairs per batch entry; descriptors), weight GEMMs 26 % (one pass over the weights for the 128 verify
rows), attention 19 % (per verify layer: INT4 K / V, scores, softmax and P' quantisation on the VXU, run in sequence,
and about 10 descriptors per sequence, the tiles taking a share of the sequences each), the three draft passes 7 %,
other VXU 5 %, KV rotations 2 %.

**Agents of one application share their prompt's prefix (November 4).**  Agents of the same application start from the
same system prompt and tool definitions; at 8k context a 6k-token shared prefix is three quarters of the KV cache each
verify step reads.  `npu-llm --shared-prefix N` (int8 / int4 KV, grouped verify): when every sequence of a batched verify
holds the same first N tokens (rounded down to 32) and is past them, each KV head's queries of all sequences are one QK
GEMM and one P.V GEMM over the prefix, reading its K / V once (sequence 0's cache: the rows are byte-identical in every
sequence, checked with `NL_SHP_CHECK=1`), then each sequence's own positions as before, its P.V accumulating onto the
prefix's.  The QK and softmax are bit-identical; P.V sums the prefix and the rest separately (fp32, as the sequencer's K
split), so greedy texts can part at near-ties: Qwen3.5-0.8B with a 450-word shared context, B = 4, k = 3: identical at
N = 256, one of four texts parting late at 32 and 512; B = 9: coherent texts, three of nine parting at an early
near-tie ("context provided" / "context you provided").  The model (`decode_step_ops(prefix=)`; the prefix streamed once
per block of mres x mt rows of the B x G x T queries, four times at 32 x 16 x 4 on a 2 MB scratchpad):

| Qwen3.5-9B, 32 agents, k = 3, 8k context | step | tok/s per agent | $ per million tokens | J/token |
|---|---|---|---|---|
| no shared prefix (the headline) | 68.6 ms | 43.9 | 0.0055 | 0.0099 |
| 4k-token shared prefix | 64.6 ms | 46.6 | 0.0052 | 0.0093 |
| 6k-token shared prefix | 63.8 ms | 47.2 | 0.0051 | 0.0091 |

**What an engine costs (November 3, P&R v17).**  The Linux SoC with four 8-lane engines (`NpuLinuxV4Config`) placed and
routed with v16's flow: 8.97 mm² of cells against v16's 4.48, +0.54 mm² of standard cells per added engine (0.22 the
engine, ~0.32 its five DMA clients: ~300 k µm² DC-equivalent, not the 120 k assumed) and +0.96 mm² of macros (its
register file and staging FIFOs as dual-port SRAM clusters; the headline's 64-lane engines keep that state in flops).
Charged at the measured DMA cost, three engines per tile tie four ($0.00553: 68.9 against 68.6 ms, 47.7 against 49.7
mm²); `study.py` keeps four.  Timing at 1 GHz after hold ECOs and one that removed hold-fix delay cells: −0.17 ns
reg→reg on 588 endpoints (~855 MHz; v16: −0.02), all of them short logic followed by FC's hold-fix delay chains into
clock-gated flop FIFOs (the four VXU store drains, the new DMA clients' skid queues), the same drain RTL that closed in
v16.  A size-only setup ECO (57,555 changes) wrecked routing (−2.16 ns) and was discarded
(`docs/results/pnr/soc_linux_v17.json`).  The step is bound by memory: at 1.48 GHz (the same 13 % shortfall at N4) the
model needs four tiles for the bandwidth and gives $0.0054, so the miss does not threaten the headline; the fix is the
flow's handling of those gated FIFOs (or a register after the drain shift), not more ECOs.

**Per-row factors over the engines (November 2).**  The chunk's T × T factor programs (decay recurrence, TRI_NEG, the
sweep's RANK1s) cost per row, and the model divided them over the tiles only; they never read the batch index, so
`split_engines` divides them over a tile's engines too.  Charged that way the step is 69.1 ms ($0.0056 at 43.6 tok/s per
agent; it was 71.6).  The board supports the method (a replay of its one-engine profile through the split rules
predicts the two-engine step within 0.3 points) but the model as a whole still overstates the two-engine gain there by
~1.2 points (−7.1 against −5.9 %), so ~0.4 ms of this is uncertain.  The model also has a lane cap per engine
(`vxu_vl_max`: 16 on the board, whose second engine is a second 16-lane engine) and `vxu_overhead` 0.78, recalibrated
from socperf_v17's k = 3 profiles (other VXU 115.9 measured against 141.7 modelled at the old 0.95; the headline's VXU is
byte-bound, so it does not move).  With it the board's steps are 5.1 to 5.6 % above the model (the LM head 12 % and the
weight GEMMs 4.5 % above it).

**Fewer passes over the DeltaNet rows (November 2).**  A profile of the verify step's VXU traffic (host emulation,
Qwen3.5-9B, 32 sequences: 123 KB per (sequence, head) pair and layer) showed the short conv's SiLU as a pass of its own
and q copied into the chunk's GEMM operand.  `npu-llm` now applies the SiLU in the conv's two readers (L2NORM_SILU,
SILU_MUL: the same uops, bit-identical) and writes q straight into the operand: 121.7 KB per pair at T = 4 and 149.5 KB
at T = 5 (it was 36.6 + 24.4 KB per row, 134 KB at T = 4, before these and the sweep); the step from 72.8 to 71.6 ms.
Texts identical with either change off (12 / 12 each), on the FPGA board too (linux-v26, 6 / 6) -- where the steps were
0.7–1.6 % slower: the two-pass L2 norm ran the SiLU twice per element, and each k-head's rows were normalised once per
v-head sharing them (two in Qwen3.5-9B), four SiLUs per q / k element against one, which a 16-lane VXU pays for.  The
norm now runs in one pass when a head fits one 256-element chunk and writes both v-heads' copies from one descriptor
(L2NORM_SILU2, its second output): each element read once and its SiLU computed once.  115.5 KB per pair at T = 4,
141.9 at T = 5: 10.3 KB + 26.3 KB per row.  Texts identical (12 / 12 on the 0.8B, the 9B at B = 4).  Fusing
the output norm and its Q8 quantisation would save ~4 KB more, but the gated norm already uses the three input streams
and the VXU's second output shares the third's address slot.

**Correction (November 1): lanes come in engines.**  The headline's 1024 lanes on three tiles meant 341 lanes per tile, but a
VXU engine holds at most 64 (`Vxu.scala`), and more would add nothing: a 256-element chunk per dependent uop is already bound
by the 5-cycle uop spacing.  One engine per tile, which is all the RTL had, would have been 94 ms and $0.0073 at 32 tok/s per
agent.  An audit of the real descriptor stream puts the VXU at 53 ms of a verify step on one engine per tile, 20 ms on four, against a
floor of 16 ms for its bytes (`docs/results/vxu_engines.log`).  So the NPU gained engines: `NpuParams.vengines`, a VEC flag
(`NPU_VF_ASYNC`) that lets the sequencer move on once an engine has taken a descriptor, and `npu-llm` `split_engines`, which
divides row-local ops by rows or batches.  SoC RTL: 1.89× on two engines, 3.31× on four, compute-bound; same tokens.  `hw.py` now
builds `vxu_lanes` as engines and charges each one's synthesised logic (superlinear: 204, 554, 1,323 k µm² at 8, 32, 64 lanes), its state
and its DMA clients; the last two are assumptions until P&R sees this configuration.  The step is unchanged at 72.8 ms; the
die goes from 46 to 49 mm² and the cost from $0.00580 to $0.00584.  `study.py` picks four engines on its own.

**Correction (October 31): per-row costs.**  The chunk's T × T factors (decay mask, M, M⁻¹, N) run one short row per
pair, and a row's uops run one after another whatever the lanes (socperf_v16: 97 cycles per row of the decay mask, 31 of
TRI_UNIT, ~55 per small GEMM entry of the doubling inverse).  That is about 1.5 % of a step on the board at 16 agents and
k = 2, so the board did not show it, but about 12 ms of the headline's step at 1,024 pairs and TD = 8, charged to
nothing: the headline was really 90 ms at $0.0063 (4 drafts), or 76 ms at $0.0060 (3 drafts).  Charging it takes the
board gap from −4.6 to −3.4 %.  `npu-llm` now computes D by recurrence (`DECAY_STEP`), M⁻¹ by a forward sweep over the
T real rows and N over its triangle: 72 ms, $0.0058.  The new programs' per-row costs are estimated from their uop
counts until the board measures them (`fpga/host/runs/batch_v24.sh`).

**Correction (October 28).**  Until then the model charged the DeltaNet layers' VXU ops by their lane-ops only, and
put this step at 65 ms ($0.0046 per million tokens at 52.6 tok/s per agent; $0.0048 at 50 without the draft window).
A host-emulation profile of the 32-agent verify step (`NL_HWPROF`, request bytes per descriptor) showed those ops
requesting 18.1 GB per step: the deferred chunk's per-pair products ran as VXU chains (a MUL then RANK1 per chunk
row for U, W and the output product, an RDOT per row for the dot products), every chain step streaming all 1,024
(sequence, head) pairs, broadcast rows re-read per row — six times the state's own traffic, and growing as TD² per
pair (T = 5 rows padded to TD = 8).  `npu-llm` now runs the chunk's wide ops over the T real rows (bit-identical) and
re-associates it into two batched GEMMs (V' = M⁻¹ (v β − (k β e) S), o = s (q e) S + N (v β − (k β e) S),
N = s ((q kᵀ) ⊙ D) M⁻¹): 4.6 GB per step.  The model charges the DeltaNet VXU ops max(lane-ops, 146 bytes per row ×
head × (dk + dv) element at the DRAM rate) — the functional model's request bytes, which count a per-row scalar
stream as full chunks where the RTL merges them into lines, so this errs high by ~7 % — the two GEMMs per pair from
the RTL unit testbench (`gen_tests.py chunk8`: 806 and 315 cycles at a 150-cycle latency), the per-row elementwise
ops (RMSNorm, SwiGLU) by their bytes too, and the descriptor count `npu-llm` issues.  Result: 85 ms, $0.0060 per
million tokens at 40 tok/s per agent, the same design; the one-pass conv then 82 ms, $0.0058 at 41.4; the lazy update 80 ms, $0.0057 at 42.6; column-group skipping (below) and the DeltaNet bytes per pair and row 78 ms, $0.0055 at 43.7, (with the state GEMM recalibrated on the testbench with the
SoC's 128 DMA read slots: 976 cycles per pair at a 150-cycle latency, 1,298 with the default 16) (`docs/results/dn_chunk_gemm.log`).  The FPGA board with the
A_KM bitstream (v14) and this `npu-llm` measures batched-MTP steps within 5–7 % of the model at 4, 16 and 32
sequences (DeltaNet at B = 16: 261.5 M cycles per step against 231.7 modelled; `docs/fpga.md`).

The model charged the state three passes before npu-llm achieved it: until the batched deferred verify (October 28)
a multi-sequence verify kept a state per token (five passes per token: 15 per step at k = 2).

Changes that would still move it, none implemented:

* **DeltaNet VXU traffic** (the largest item, 0.60 ms per layer).  Done: the short conv in one pass per sequence
  (VXU LD / ST at row offsets, NPU_CAPS_LDOFF, CONVT_T: the window and weight rows read once, −0.70 GB per step,
  `docs/results/vxu_ldoff.log`; 146 → 124 bytes per element).  Left: the norms, l2 norms and the chunk's single-pass
  elementwise ops (fusing kβ, q, kβe and qe into one pass saves ~0.12 GB per step, < 1 %).
* **The dot-product GEMM's FMA chain** (done).  [k β ; q] kᵀ fills one FP32 accumulator tile per pair, and the
  GEMM engine stepped through all fmaLat column groups per k and row tile even for N ≤ nt.  It now skips the empty
  ones when several row tiles keep the FMA pipeline busy (NPU_CAPS_GSKIP), and npu-llm runs the dot products over 4
  pairs per batch entry: 806 → 344 cycles per pair on the headline tile's RTL (`docs/results/gemm_gskip.log`).
* **Lazy state update** (`npu-llm --dn-lazy`, done; the default at 4 or more sequences): every other step's rank-T
  update is kept pending and folded into the next (K = 2T); the pending step's dot products ride in the dot-product
  GEMM and its state product takes alpha = E plus one accumulating output-sized GEMM.  FPGA board: −2.9 / −3.0 % per
  step at 16 / 32 sequences, the texts unchanged; in the picks (`state_lazy` follows npu-llm's default).  (Widening
  the GEMM epilogue to 32 fp16 columns per cycle would halve the update in the unit testbench, but at the headline
  the update is bound by each tile's share of DRAM bandwidth already.)
* **(Rejected) an 8-bit DeltaNet state.** The state is 20 % of the step, all traffic; stored in 8 bits it would be
  about half. But the recurrence compounds the rounding: Qwen3.5-9B teacher-forced over 2.2k tokens against fp32
  (`eval/dn_state_precision.py`, `eval/reports/dn_state_qwen3.5-9b.json`), top-1 agreement / perplexity: fp16 99.6 % /
  −0.03 %, FP8 E4M3 with a scale per state row 88.6 % / +5.2 %, INT8 per row 81.6 % / +8.6 %, plain FP8 64 % / +66 %.
  The state stays fp16.
* **Attention descriptors for all sequences at once.** The QK, softmax and P·V of every sequence are separate
  descriptors because each has its own KV length (a P-register). A per-batch-entry length (and cache write
  position) read from a table by the GEMM and VXU address generators would issue them once per layer: about −5 % on
  the 9B step, and more for Gemma-4-12B (48 attention layers: its multi-agent cost rose 32 % when the model started
  counting these descriptors).

* **Concurrent engines.** The sequencer runs one descriptor at a time (`NpuRoCC.scala`: launch, wait for done,
  drain), and the engines share the DMA's client ports, switched by the active engine. Overlapping the VXU's softmax
  for one sequence with the GEMM engine's QK / P·V of the next (about 3.6 ms of the 72 ms, −5 %) needs per-engine
  DMA clients (11 read / 4 write instead of 5 / 2, each with its reorder buffer), an async descriptor flag and fence,
  and npu-llm emitting sequences with two register banks and double-buffered scores. (A sequencer-only version was
  tried in RTL: the asynchronous engine lost its DMA port when the next descriptor took it, and hung.)
* **One pass over the DeltaNet state.** The state is read by the state GEMM and again (and written) by the update; a
  descriptor that keeps each (sequence, head) state — 32 KB in fp16 — resident between the two would cut the state
  traffic by a third (about −4 %). It needs the MXU's B operand and the epilogue's old-C ring fed from one buffer.
* **Attention scores on chip** (rejected).  At the headline the score traffic bounds a verify layer's softmax (0.62 ms
  against 0.43 of lane-ops), and one sequence's scores (~1.6 MB with P') would fit a larger L2 -- but QK writes them
  while the sequence's K cache (~4 MB per layer) streams through the same L2, three tiles at once, so without
  non-allocating KV reads they would be evicted before the softmax reads them.
* **Descriptor overhead.**  5.8 % of the headline step (1.2 µs each, ~2,000 cycles at 1.7 GHz).  Descriptors are
  already streamed ahead of execution and the drain waits only for the L2's write acks; the rest is each engine's
  own fill and drain (microprogram fetch, the first A / B rows' latency, the epilogue's last writes).  Halving it
  (−2.9 %) needs operand prefetch across descriptors or concurrent engines (below).
