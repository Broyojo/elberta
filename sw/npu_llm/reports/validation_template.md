# npu-llm validation report

Engine: `sw/npu_llm` (C++17, no PyTorch).  Every tensor operation is an Xnpu
descriptor (GEMM / VEC microprogram / GATHER / COPY2D / P-register ops); the CPU
writes token ids and positions, sets P-registers and issues one `npu.exec` per
decode step (3 per MTP round).  All results below were produced on the EIC
server under **host emulation** (descriptors executed by the functional model
`npu/func`, which is bit-exact for the integer GEMMs, data movement and the VXU
uops) unless noted.  The riscv64 build runs the same code with the real
`custom-0` instructions (section 6).

Models: Qwen3.5-0.8B / 2B / 4B / 9B (`Qwen/Qwen3.5-*`), Gemma-4-E4B-it
(`google/gemma-4-E4B-it`, and its QAT q4_0 checkpoint) and Gemma-4-12B-it
(`google/gemma-4-12B-it-qat-q4_0-unquantized`, the dense "unified" text model).

| what | status |
|---|---|
| Qwen3.5 0.8B / 2B / 4B / 9B (hybrid Gated-DeltaNet + gated attention, partial RoPE, zero-centred q/k norms, output gate, MTP head) | fp32-exact vs HF (max abs logit diff ≤ 1e-4), W4A8 + KV8 matches the PyTorch emulation of the same numerics 25/25 |
| Gemma 4 E4B (PLE, KV sharing, sliding/global, proportional RoPE, softcap) and 12B (k_eq_v global layers) | fp32-exact vs HF (≤ 2e-4 / 1.1e-3), incl. 2.5k-token contexts (5× / 2.5× the sliding windows) |
| execution modes | chunked prefill (WY DeltaNet), T=1 decode, T=k+1 verify (deferred chunked DeltaNet), MTP rounds, batched decode — all validated against HF teacher-forced logits |
| speculative decoding | MTP (k = 1..4, draft vocabulary option), prompt-lookup n-gram; DeltaNet rollback via deferred fix-up or state slots |
| riscv64 | static binary, 55+ inline `custom-0` instructions, same output under the Xnpu QEMU |

## 1. Accuracy against Hugging Face

Method (`tools/validate.py`): HF transformers (fp32, eager attention) greedily
generates 24 tokens after the prompt "The history of the transistor begins in"
(Gemma: with BOS) and then runs one teacher-forced forward over prompt +
generation; the engine is teacher-forced over the same ids (`--eval-logits`) and
logits are compared over the generated region (25 positions: last prompt token
+ 24 generated).  Runs:

* `exact_kv{f32,bf16,8}_{prefill,decode,verify}` — `.npullm` with **bf16 weights**
  (lossless: the checkpoints are bf16; Qwen3.5-0.8B uses f32) and fp32
  activations, i.e. the same math as the HF fp32 model; KV cache f32 / bf16 /
  int8.  *prefill*: whole sequence in 64-token chunks (chunked WY DeltaNet);
  *decode*: prompt prefilled, then one T=1 step per token; *verify*: prompt
  prefilled, then T=4 verify steps (deferred chunked DeltaNet + fix-up).
* `w4a8_kv8_*` — Q4 weights (block-32, fp16 scales; GGML Q4_0 RTN; Gemma-12B:
  `--q4-qat`, which recovers the QAT grid), int8 activations (block-32 fp16
  scales), LM head Q8, int8 KV cache.  Compared both with HF fp32 (= effect of
  quantisation) and with `hf_fakequant` = HF + `eval/npu_numerics.py`
  (`w4-rtn_a8_kv8_lm8`: an independent PyTorch emulation of exactly these
  numerics, incl. the KV8/P8 attention) — this checks the implementation.
* `_long` rows: a 2,439-token (Qwen) / 2,546-token (Gemma) prompt, 8 generated
  tokens: chunked prefill over 38–40 chunks, sliding windows (512 / 1024) and
  windowed KV reads exercised.

@@VALIDATION_TABLE@@

Notes:

* The exact path agrees with HF fp32 to ~1e-4 (Qwen) and 2e-4 / 1.1e-3 (Gemma
  E4B / 12B, whose logits are larger before softcapping) in all three execution
  modes; the remaining difference is fp32 summation order.
* W4A8 + KV8 vs the PyTorch emulation of the same numerics: 25/25 top-1 for every
  Qwen size and Gemma E4B (min cosine ≥ 0.998).  Residual differences come from
  int8 rounding flips of activations whose fp32 values differ in the last bits
  (summation order of GEMM / DeltaNet / softmax) — they are much smaller than
  the quantisation effect itself (compare the `hf_fp32` rows).
* Gemma-4-12B's `hf_fakequant` reference quantises the QAT weights with GGML RTN
  (`d = max/−8`), which does not reproduce the QAT grid (≈5% weight error); the
  engine's `--q4-qat` weights do (0.13%), so that comparison is not
  like-for-like; vs HF fp32 the 12B W4A8 path keeps 24/25 top-1.
* Long context, Gemma-4-12B exact path (2,546 tokens): 9/9 top-1, cosine
  0.99998, KL 7e-7, but max abs logit difference 0.14 while HF eager vs HF SDPA
  differ by only 0.0025 on the same ids.  Root cause identified: the engine's
  RoPE tables use correctly rounded inverse frequencies, torch's float32 `pow`
  is ≤ 1 ULP off for about a third of them (angle difference up to 2.4e-4 rad at
  position 2,500); Gemma's unscaled attention logits (scale 1.0) turn that into a
  visible logit difference.  Qwen (scale 1/√d) is unaffected at the same context
  (6e-5).  Matching torch bit-for-bit would require reproducing its vectorised
  `powf`; not done.
* KV8 on Gemma-4-12B is lossy *by itself*: HF with eval's KV8-only emulation
  (`w16_a16_kv8`) also drops to 23/25 top-1 / cosine 0.95 vs fp32, and the engine's
  KV8 path agrees with that emulation 25/25 (table below) — the sensitivity
  comes from the model (attention scale 1.0 with RMS-normalised q/k, 512-dim
  global heads with a single KV head), not the engine.  bf16 KV keeps 25/25.
* Gemma-4-E4B, QAT checkpoint (`gemma4-e4b-qat`): Q4 weights from `--q4-qat`
  (recovers the q4_0 grid to 0.13%) vs HF fp32 of the same QAT checkpoint: 25/25,
  cosine 0.9993 (vs 18/25 / 0.82 with RTN on the non-QAT checkpoint).

@@KV8_TABLE@@

### MTP draft equivalence

The MTP drafts of the engine (fp32 weights, f32 KV) were compared anchor by
anchor with `eval/mtp.py` (`QwenMTP.draft_chain`, the reference used for the
acceptance study in `eval/`): every draft chain of every speculative round was
identical (`tools/mtp_ref.py`).

## 2. Speculative decoding

`tools/bench_spec.py`: 8 chat prompts (code, function calling, JSON, SQL,
lists, explanations; `tools/data/spec_prompts.txt`), greedy, up to 96 new
tokens, W4A8 + KV8.  *tokens/step* = generated tokens per main-model step
(verify round); *descriptors/step* counts every graph of a round (verify,
DeltaNet fix-up, MTP batch + chained drafts); `mtp_k3_dv32k` limits the draft
LM head to the first 32,768 token ids.

@@BENCH_TABLE@@

Exactness: speculative decoding returns the tokens the *verify* computation
ranks first.  With k = 2 and k = 4 (T = 3 / 5) the verify step uses the
per-token DeltaNet recurrence (state slots) and, for the KV8 attention, the
decode attention tail per query row (`softmax_pq2_dec` + M = 1 P·V GEMM with
KV length pos+t+1 stepped by in-stream `ADDR`s) — exactly the arithmetic of the
corresponding T = 1 decode steps — and every output is token-identical to plain
greedy decoding (0.8B 8/8, 4B 4/4; n-gram verify likewise).  With k = 1
and 3 (T = 2 / 4, power of two) the default deferred **chunked** verify is used:
its fp32 rounding differs slightly, and near-ties of the greedy argmax can flip
(W4A8 amplifies last-bit differences through activation quantisation).  At the
first differing token the plain-greedy top-2 margin is tiny:

@@DIV_TABLE@@

(`--gdn mxu-slots` forces the per-token verify for every T when bit-exact
greedy equivalence matters; it costs ~3× the DeltaNet state traffic of a verify
step.)

## 3. Descriptors, MACs and DRAM traffic per step

Traces (`tools/collect_traces.sh`; JSON in `reports/traces/`): every descriptor
of a captured graph with op, label, layer, shape, dtypes, INT/FP MACs, VXU
lane-ops (uops × 256 lanes), the functional model's stream byte counters, and
the unique DRAM footprint (64-byte lines read / written per descriptor — each
descriptor streams its operands once, nothing is assumed to stay on chip
between descriptors); plus per-label and per-layer aggregates.  W4A8 + KV8
(LM head Q8).

@@TRACE_TABLE@@

Reading the table:

* Decode is dominated by weight streaming: Q4 body + Q8 LM head (0.8B: the
  248k×1024 Q8 head is 271 MB of the 643 MB).  DeltaNet state traffic per decode
  step (3 reads + 2 writes of the fp32 state per layer: decay, [u;p] GEMM,
  rank-1 update) is 77 MB (0.8B) / 206 MB (9B).
* **With MTP speculation** (k = 3) one round = the verify step (≈ one decode
  step: the deferred chunked verify reads the state twice; the fix-up applies
  only the accepted tokens) + the DeltaNet fix-up + the MTP graph.  DRAM per
  generated token (tokens/round from the benchmark):

  | model | plain decode | MTP k=3, full draft head | MTP k=3, 32k draft vocabulary |
  |---|---|---|---|
  | Qwen3.5-0.8B | 643 MB | 689 MB (+7%) | **383 MB (−40%)** |
  | Qwen3.5-4B | 2921 MB | 1792 MB (−39%) | **1285 MB (−56%)** |
  | Qwen3.5-9B | 5213 MB | 2938 MB (−44%) | **2185 MB (−58%)** |

  With the full 248k-row draft head the MTP graph re-reads the LM head for
  each of the 3 drafts (0.8B: 3 × 271 MB), which cancels the gain on the small
  model; the truncated draft vocabulary costs some acceptance (4B: 2.97 → 2.77
  tokens/round) but wins overall.  A verify step with T = 5 (n-gram k = 4, not a
  power of two) uses the per-token state-slot recurrence and moves more state
  (0.8B: 992 MB).
* Batched decoding (B = 4) amortises the weights: 229 MB/token (0.8B), 906 MB
  (4B), 1.48 GB (9B) — and costs only 662 / 928 descriptors per step for 4
  sequences (DeltaNet recurrence and conv of all sequences in one descriptor each).

### Gated DeltaNet mapping (MXU) — per layer

Per DeltaNet layer (all heads batched in every descriptor), from the traces:

| model, step | recurrence descriptors | GEMMs | FP32 MACs | VXU lane-ops | state DRAM |
|---|---|---|---|---|---|
| 0.8B decode (16 heads, 128×128 state) | 4 (decay, [u;p] GEMM, δ/o, rank-1 GEMM) + 1 `ADDR` | 2 | 0.79 M | 1.40 M | 4.3 MB |
| 9B decode (32 heads) | 4 + 1 `ADDR` | 2 | 1.57 M | 2.80 M | 8.6 MB |
| 0.8B prefill, 64-token chunk | 32 (chunk: 12, inversion: 12, state: 8) + gates 2 | 21 + 1 (gate transpose) | 110 M | 22 M + 1.4 M (gates) | 24.5 MB |
| 9B prefill, 64-token chunk | 32 + 2 | 21 + 1 | 221 M | 45 M + 1.4 M | 49 MB |

The whole DeltaNet layer at decode is 21 descriptors (6 GEMMs: in_proj,
recurrence ×2, out_proj, MLP ×2).  Compared with the first implementation (one
fused VXU `gdn_step` program per token, `--gdn vxu`), decode VXU lane-ops per
token fell from 286 M to 56 M (0.8B) at +6% DRAM (3R+2W instead of 1R+1W of the
state); a 22-token prefill fell from 6.3 G to 1.0 G lane-ops and from 1.58 GB to
1.12 GB DRAM (state read/written once per chunk instead of once per token).  The
prefill gates (`gdn_gate_rows_log`: all heads of a token in one row, then an
identity-GEMM transpose to head-major, bit-identical results) cost 1.4 M lane-ops
per layer and 64-token chunk instead of 22 M (0.8B) / 44 M (9B) with one head per
256-lane row.

### VXU microprogram costs (lane-ops per element / per score)

Loop-invariant scalar math (rsqrt of the mean square, softmax max-shift and
1/sum) is now computed once per row outside the chunk loops — bit-identical
results, checked against the previous programs.  New decode-attention programs:
`softmax_dec` (no mask stream / causal logic, fused `x·scale − max`) and
`softmax_pq2_dec` (softmax + V-scale prescale + block-32 P' quantisation in
**two** passes: the int8 values of a block of P' = (e/Σe)·v_scale do not depend on
1/Σe, so pass 2 quantises e·v_scale while accumulating Σe, and a pass over the
len/32 fp16 block scales applies 1/Σe).  Lane-ops = uops issued × 256 lanes,
divided by the elements of the row (static count from the microprogram control
flow; long rows: 4096 elements, attention 8192 scores):

| operation (per element / per attention score) | before | after | model/workloads.py |
|---|---|---|---|
| **decode attention: softmax + P' quantisation (per score)** | **111.2** (softmax 87.2 + QUANT_Q8_PRESCALE 24.1) | **45.6** (`softmax_pq2_dec`, one descriptor) | 120 |
| softmax only (bf16/f32 KV, per score) | 87.2 | 43.4 (`softmax_dec`) | |
| prefill / verify softmax (causal, per score) | 87.3 | 74.0 | |
| RMSNorm (f32 out) | 27.2 | 12.2 | 30 |
| RMSNorm + Q8 activation quant (fused `rmsnorm_q8`, the engine's norm) | 46.2 | 31.2 | 30 + 24 |
| residual add | — (fused into the output-projection GEMM: `ACCUM`, beta = 1 → 0 VXU ops) | 0 (Qwen); Gemma post-norm + add: 14.2 (`rmsnorm_add`) | 7 |
| Q8 activation quantisation (`quant_q8`) | 22.1 | 22.1 (unchanged) | 24 |
| SwiGLU (f32 out, per output element) | 30.0 | 30.0 | 32 |
| SwiGLU + Q8 quant (fused `swiglu_q8`, the engine's MLP activation) | 52.1 (separate) | 49.0 | 32 + 24 |
| l2norm | 24.2 | 9.2 | |
| layernorm | 36.2 | 20.2 | |
| rmsnorm_gated (DeltaNet output norm) | 53.2 | 38.2 | |
| softmax_win (sliding window) | 90.3 | 77.0 | |

Rows shorter than 256 elements pay for padding lanes (e.g. a 1024-element
attention row: 49.8 lane-ops/score for `softmax_pq2_dec`).  The P' block-error
of `softmax_pq2_dec` equals the old path's (tests/test_ops.cc); note that for
long contexts the fp16 block scales of tiny probabilities become subnormal
(both paths, and eval's emulation).

## 4. Batched decoding

`--batch B` decodes B independent sequences (own KV caches, DeltaNet states,
lengths).  Batched outputs are token-identical to running each prompt alone
(checked for B = 3 on Qwen3.5-0.8B W4A8).  Descriptors per step: 0.8B 518
(B=1) → 662 (B=4); 9B 736 → 928.

## 5. Example generations (greedy, W4A8 + KV8, chat template)

@@EXAMPLES@@

## 6. riscv64 Linux build

`cmake -DNPU_TARGET=riscv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux.cmake`
with the bootlin riscv64 glibc toolchain (gcc 13.3) produces a static binary
whose `npu_rocc.h` inline asm emits the Xnpu `custom-0` instructions (no
functional model linked).  Run under the Xnpu QEMU of `sw/qemu`
(`qemu-riscv64` + `libxnpu`):

@@RISCV@@

## 7. Limitations

* Host emulation is slow (functional model): ~0.3–1 tokens/s for 0.8B–9B; all
  timing must come from the performance model (`model/`) fed with the traces.
* MTP is implemented for B = 1; the deferred chunked verify supports one
  sequence (sequence 0) per verify step.
* Gemma 4: no speculative drafter (the official `*-assistant` drafter
  cross-attends to the target's KV — not implemented); n-gram drafting works.
  Sliding-window layers keep a full-length cache (reads are windowed).
* KV cache capacity is fixed at engine creation (`--ctx`); no paging / prefix
  sharing.  Up to 7 (Qwen) / 6 (Gemma) sequences per engine (P-register budget).
* Sampling is greedy (argmax on the NPU); temperature / top-p sampling is not
  implemented.
* The built-in tokenizer approximates the Unicode classes of the pre-tokenizer
  regex (exact for ASCII/Latin text); validation used HF token ids.
* Gemma per-layer embeddings (E4B: 262k × 10752) are stored in bf16 (5.6 GB of
  the file) — only one 21 KB row per token is read.
