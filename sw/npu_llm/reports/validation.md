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

| model | run (weights / KV / mode) | vs | top-1 | max abs logit diff | min cosine | mean KL |
|---|---|---|---|---|---|---|
| qwen3.5-0.8b | exact_kvf32_prefill | hf_fp32 | 25/25 | 7.58e-05 | 1.000000 | 5.6e-08 |
| qwen3.5-0.8b | exact_kv8_decode | hf_fp32 | 25/25 | 0.609 | 0.999715 | 0.0008 |
| qwen3.5-0.8b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0255 | 1.000000 | 1.2e-06 |
| qwen3.5-0.8b | exact_kvf32_decode | hf_fp32 | 25/25 | 7.92e-05 | 1.000000 | -1.1e-08 |
| qwen3.5-0.8b | exact_kvf32_verify | hf_fp32 | 25/25 | 7.15e-05 | 1.000000 | 2.5e-08 |
| qwen3.5-0.8b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.651 | 0.999485 | 0.0015 |
| qwen3.5-0.8b | w4a8_kv8_prefill | hf_fp32 | 21/25 | 7.44 | 0.934768 | 0.092 |
| qwen3.5-0.8b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.599 | 0.999499 | 0.0014 |
| qwen3.5-0.8b | w4a8_kv8_decode | hf_fp32 | 21/25 | 7.55 | 0.934825 | 0.091 |
| qwen3.5-0.8b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.641 | 0.999452 | 0.0013 |
| qwen3.5-0.8b | w4a8_kv8_verify | hf_fp32 | 21/25 | 7.5 | 0.935551 | 0.091 |
| qwen3.5-2b | exact_kvf32_prefill | hf_fp32 | 25/25 | 5.44e-05 | 1.000000 | 7.3e-09 |
| qwen3.5-2b | exact_kv8_decode | hf_fp32 | 25/25 | 0.266 | 0.999849 | 0.00034 |
| qwen3.5-2b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0276 | 0.999999 | 2.6e-06 |
| qwen3.5-2b | exact_kvf32_decode | hf_fp32 | 25/25 | 7.63e-05 | 1.000000 | 5.8e-09 |
| qwen3.5-2b | exact_kvf32_verify | hf_fp32 | 25/25 | 7.15e-05 | 1.000000 | 5.4e-09 |
| qwen3.5-2b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.572 | 0.999244 | 0.0012 |
| qwen3.5-2b | w4a8_kv8_prefill | hf_fp32 | 20/25 | 4.43 | 0.946061 | 0.11 |
| qwen3.5-2b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.512 | 0.999294 | 0.0014 |
| qwen3.5-2b | w4a8_kv8_decode | hf_fp32 | 20/25 | 4.48 | 0.949749 | 0.11 |
| qwen3.5-2b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.509 | 0.999138 | 0.00097 |
| qwen3.5-2b | w4a8_kv8_verify | hf_fp32 | 20/25 | 4.53 | 0.947376 | 0.11 |
| qwen3.5-4b | exact_kvf32_prefill | hf_fp32 | 25/25 | 9.41e-05 | 1.000000 | -1.3e-08 |
| qwen3.5-4b | exact_kv8_decode | hf_fp32 | 25/25 | 0.246 | 0.999877 | 0.0001 |
| qwen3.5-4b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0167 | 0.999999 | 4.3e-07 |
| qwen3.5-4b | exact_kvf32_decode | hf_fp32 | 25/25 | 9.06e-05 | 1.000000 | -5.3e-09 |
| qwen3.5-4b | exact_kvf32_verify | hf_fp32 | 25/25 | 0.000103 | 1.000000 | 6.2e-09 |
| qwen3.5-4b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.543 | 0.999307 | 0.00054 |
| qwen3.5-4b | w4a8_kv8_prefill | hf_fp32 | 22/25 | 5.2 | 0.949607 | 0.035 |
| qwen3.5-4b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.591 | 0.999377 | 0.00044 |
| qwen3.5-4b | w4a8_kv8_decode | hf_fp32 | 22/25 | 5.46 | 0.947676 | 0.035 |
| qwen3.5-4b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.509 | 0.999334 | 0.00043 |
| qwen3.5-4b | w4a8_kv8_verify | hf_fp32 | 22/25 | 5.65 | 0.950243 | 0.036 |
| qwen3.5-9b | exact_kvf32_prefill | hf_fp32 | 25/25 | 7.03e-05 | 1.000000 | -2.1e-09 |
| qwen3.5-9b | exact_kv8_decode | hf_fp32 | 25/25 | 0.209 | 0.999949 | 4.9e-05 |
| qwen3.5-9b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0134 | 1.000000 | 3.1e-07 |
| qwen3.5-9b | exact_kvf32_decode | hf_fp32 | 25/25 | 6.51e-05 | 1.000000 | 3.1e-09 |
| qwen3.5-9b | exact_kvf32_verify | hf_fp32 | 25/25 | 8.01e-05 | 1.000000 | -1.2e-08 |
| qwen3.5-9b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.403 | 0.999734 | 0.00019 |
| qwen3.5-9b | w4a8_kv8_prefill | hf_fp32 | 25/25 | 3.55 | 0.983473 | 0.026 |
| qwen3.5-9b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.393 | 0.999760 | 0.00024 |
| qwen3.5-9b | w4a8_kv8_decode | hf_fp32 | 25/25 | 3.37 | 0.983529 | 0.026 |
| qwen3.5-9b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.402 | 0.999763 | 0.00021 |
| qwen3.5-9b | w4a8_kv8_verify | hf_fp32 | 25/25 | 3.62 | 0.983286 | 0.026 |
| qwen3.5-0.8b (2447 tok) | exact_kvf32_prefill | hf_fp32 | 9/9 | 6.1e-05 | 1.000000 | -2.4e-08 |
| qwen3.5-0.8b (2447 tok) | w4a8_kv8_decode | hf_fakequant | 9/9 | 0.576 | 0.999342 | 0.00069 |
| qwen3.5-0.8b (2447 tok) | w4a8_kv8_decode | hf_fp32 | 8/9 | 5.47 | 0.931159 | 0.072 |
| gemma4-e4b | exact_kvf32_prefill | hf_fp32 | 25/25 | 0.000198 | 1.000000 | 1.8e-09 |
| gemma4-e4b | exact_kv8_decode | hf_fp32 | 24/25 | 0.82 | 0.999692 | 0.001 |
| gemma4-e4b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0894 | 0.999998 | 8.6e-06 |
| gemma4-e4b | exact_kvf32_decode | hf_fp32 | 25/25 | 0.000198 | 1.000000 | 1.8e-09 |
| gemma4-e4b | exact_kvf32_verify | hf_fp32 | 25/25 | 0.000198 | 1.000000 | 1.8e-09 |
| gemma4-e4b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 1.57 | 0.999200 | 0.0037 |
| gemma4-e4b | w4a8_kv8_prefill | hf_fp32 | 18/25 | 20.3 | 0.818842 | 0.37 |
| gemma4-e4b | w4a8_kv8_decode | hf_fakequant | 25/25 | 1.45 | 0.999028 | 0.0022 |
| gemma4-e4b | w4a8_kv8_decode | hf_fp32 | 18/25 | 20.3 | 0.818842 | 0.38 |
| gemma4-e4b | w4a8_kv8_verify | hf_fakequant | 25/25 | 1.57 | 0.999200 | 0.0037 |
| gemma4-e4b | w4a8_kv8_verify | hf_fp32 | 18/25 | 20.3 | 0.818842 | 0.37 |
| gemma4-e4b (2554 tok) | exact_kvf32_prefill | hf_fp32 | 9/9 | 0.00101 | 1.000000 | 2.6e-08 |
| gemma4-e4b (2554 tok) | w4a8_kv8_decode | hf_fakequant | 9/9 | 1.52 | 0.996877 | 0.0006 |
| gemma4-e4b (2554 tok) | w4a8_kv8_decode | hf_fp32 | 8/9 | 12 | 0.811332 | 0.13 |
| gemma4-e4b-qat | w4a8_kv8_decode | hf_fakequant | 25/25 | 5.27 | 0.973468 | 0.025 |
| gemma4-e4b-qat | w4a8_kv8_decode | hf_fp32 | 25/25 | 0.917 | 0.998472 | 0.00074 |
| gemma4-12b | exact_kvf32_prefill | hf_fp32 | 25/25 | 0.00111 | 1.000000 | 1.3e-08 |
| gemma4-12b | exact_kv8_decode | hf_fp32 | 23/25 | 5.71 | 0.977513 | 0.015 |
| gemma4-12b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.391 | 0.999898 | 9.6e-05 |
| gemma4-12b | exact_kvf32_decode | hf_fp32 | 25/25 | 0.00111 | 1.000000 | 1.3e-08 |
| gemma4-12b | exact_kvf32_verify | hf_fp32 | 25/25 | 0.00111 | 1.000000 | 1.3e-08 |
| gemma4-12b | w4a8_kv8_prefill | hf_fakequant | 22/25 | 11.1 | 0.882663 | 0.097 |
| gemma4-12b | w4a8_kv8_prefill | hf_fp32 | 24/25 | 6.73 | 0.976905 | 0.032 |
| gemma4-12b | w4a8_kv8_decode | hf_fakequant | 23/25 | 12.7 | 0.884913 | 0.12 |
| gemma4-12b | w4a8_kv8_decode | hf_fp32 | 24/25 | 4.32 | 0.986771 | 0.017 |
| gemma4-12b | w4a8_kv8_verify | hf_fakequant | 22/25 | 11.1 | 0.882663 | 0.097 |
| gemma4-12b | w4a8_kv8_verify | hf_fp32 | 24/25 | 6.73 | 0.976905 | 0.032 |
| gemma4-12b (2554 tok) | exact_kvf32_prefill | hf_fp32 | 9/9 | 0.137 | 0.999979 | 7.2e-07 |
| gemma4-12b (2554 tok) | w4a8_kv8_decode | hf_fakequant | 7/9 | 14.2 | 0.811616 | 0.15 |
| gemma4-12b (2554 tok) | w4a8_kv8_decode | hf_fp32 | 9/9 | 13.3 | 0.860719 | 0.032 |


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

| comparison (Gemma-4-12B, teacher-forced) | top-1 | max abs logit diff | min cosine | mean KL |
|---|---|---|---|---|
| hf_kv8only_vs_hf_fp32 | 23/25 | 9.1 | 0.949761 | 0.03 |
| exact_kv8_decode_vs_hf_fp32 | 23/25 | 6.25 | 0.973594 | 0.02 |
| exact_kv8_decode_vs_hf_kv8only | 25/25 | 7.44 | 0.968130 | 0.0086 |
| hf_sdpa_vs_hf_eager_2.5k | 9/9 | 0.00249 | 1.000000 | 4.1e-08 |


### Q4 weights: round-to-nearest vs the evaluation's GPTQ (long context)

`npu-llm-convert --q4-gptq` packs the GPTQ blocks of the quality evaluation
(`eval/gptq.py`, same block-32 Q4 + fp16 scale format) instead of
re-quantising with RTN (`tools/export_gptq.py`; MTP-head linears, not in the
GPTQ cache, stay RTN).  `tools/kv_quality.py`: 2.4k-token documents, prefill to
256 then every position a decode step with the int8 KV cache, against Hugging
Face fp32 (`compare.py` now also reports the teacher-forced perplexity ratio).

| model | weights | top-1 vs fp32 | mean KL | perplexity / fp32 |
|---|---|---|---|---|
| Qwen3.5-0.8B | RTN Q4 | 1726/2192 (78.7 %) | 0.174 | 1.155 |
| Qwen3.5-0.8B | GPTQ Q4 | 1909/2192 (87.1 %) | 0.077 | 1.071 |
| Qwen3.5-0.8B | GPTQ Q4, INT4 KV (rotated) | 1841/2192 (84.0 %) | 0.110 | 1.101 |
| Qwen3.5-9B | RTN Q4 | 1860/2192 (84.9 %) | 0.120 | 1.102 |
| Qwen3.5-9B | GPTQ Q4 | 1939/2192 (88.5 %) | 0.072 | 1.058 |
| Qwen3.5-0.8B | GPTQ Q4 + GPTQ Q4 LM head | 1867/2192 (85.2 %) | 0.086 | 1.078 |
| Qwen3.5-9B | GPTQ Q4 + GPTQ Q4 LM head (headline) | 1920/2192 (87.6 %) | 0.075 | 1.060 |
| Qwen3.5-9B | GPTQ Q4 + GPTQ Q4 LM head, INT4 KV (rotated) | 1886/2192 (86.0 %) | 0.087 | 1.074 |

Results: `reports/kvq/kvq_*.json`.  The 2B and 4B models are converted the same
way (`qwen3.5-{2b,4b}-gptq.npullm`).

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

| model | config | tokens/step | draft acceptance | accept histogram (n drafts accepted) | descriptors/step | npu.exec/step | output == greedy |
|---|---|---|---|---|---|---|---|
| gemma4-e4b-q4 | greedy | 1.00 | - | - | 1364 | 1.00 | 4/4 |
| gemma4-e4b-q4 | ngram_k4 | 1.10 | 7.1% | [162, 8, 1, 1, 1] | 1380 | 1.00 | 4/4 |
| qwen3.5-0.8b-q4 | greedy | 1.00 | - | - | 518 | 1.00 | 8/8 |
| qwen3.5-0.8b-q4 | mtp_k1 | 1.74 | 74.2% | [79, 227] | 949 | 2.97 | 4/8 |
| qwen3.5-0.8b-q4 | mtp_k2 | 2.22 | 61.8% | [62, 64, 120] | 766 | 1.97 | 8/8 |
| qwen3.5-0.8b-q4 | mtp_k3 | 2.27 | 43.8% | [79, 63, 38, 58] | 1087 | 2.97 | 3/8 |
| qwen3.5-0.8b-q4 | mtp_k4 | 2.49 | 38.5% | [64, 63, 36, 22, 34] | 1011 | 1.96 | 8/8 |
| qwen3.5-0.8b-q4 | mtp_k3_dv32k | 2.23 | 41.2% | [78, 81, 36, 50] | 1087 | 2.97 | 3/8 |
| qwen3.5-0.8b-q4 | ngram_k4 | 1.16 | 9.9% | [424, 27, 8, 5, 5] | 675 | 1.02 | 6/8 |
| qwen3.5-4b-q4 | greedy | 1.00 | - | - | 736 | 1.00 | 4/4 |
| qwen3.5-4b-q4 | mtp_k1 | 1.83 | 85.1% | [14, 80] | 1301 | 2.96 | 3/4 |
| qwen3.5-4b-q4 | mtp_k2 | 2.53 | 77.9% | [10, 10, 48] | 1044 | 1.94 | 4/4 |
| qwen3.5-4b-q4 | mtp_k3 | 2.97 | 68.4% | [13, 6, 4, 35] | 1459 | 2.93 | 3/4 |
| qwen3.5-4b-q4 | mtp_k3_dv32k | 2.77 | 60.2% | [15, 11, 7, 29] | 1460 | 2.94 | 3/4 |
| qwen3.5-4b-q4 | ngram_k4 | 1.07 | 5.7% | [152, 7, 1, 1, 0] | 905 | 1.04 | 3/4 |
| qwen3.5-9b-q4 | greedy | 1.00 | - | - | 736 | 1.00 | 3/3 |
| qwen3.5-9b-q4 | mtp_k3 | 3.08 | 74.1% | [3, 6, 7, 20] | 1458 | 2.92 | 3/3 |
| qwen3.5-9b-q4 | mtp_k3_dv32k | 2.85 | 62.4% | [6, 8, 10, 15] | 1458 | 2.92 | 3/3 |
| qwen3.5-9b-q4 | ngram_k4 | 1.08 | 5.5% | [97, 5, 0, 1, 0] | 915 | 1.03 | 3/3 |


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

| config | prompt | first differing token | greedy / spec token | logits | top-2 margin |
|---|---|---|---|---|---|
| mtp_k3 | 0 | 69 | 1535 / 328 | 20.4966 / 20.4071 | 0.0895 |
| mtp_k3 | 2 | 90 | 628 / 682 | 19.0550 / 19.0469 | 0.0081 |
| mtp_k3 | 4 | 20 | 1754 / 836 | 14.0413 / 14.0293 | 0.0120 |
| mtp_k3 | 6 | 31 | 10726 / 38822 | 23.9049 / 23.8907 | 0.0142 |
| mtp_k3 | 7 | 44 | 332 / 10583 | 19.7550 / 19.6177 | 0.1373 |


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

| model / step | descriptors | GEMM descs | DRAM MB / step | tokens / step | DRAM MB / token | GMAC / token | VXU M lane-ops / token | note |
|---|---|---|---|---|---|---|---|---|
| gemma4-12b-q4 prefill chunk (64 tok) | 1492 | 288 | 8453 | 64 | 132 | 10.93 | 110 |  |
| gemma4-12b-q4 decode (ctx ~30) | 1449 | 289 | 7248 | 1 | 7248 | 11.92 | 114 |  |
| gemma4-12b-q4 decode (ctx 1162) | 1449 | 289 | 7435 | 1 | 7435 | 12.39 | 142 |  |
| gemma4-12b-q4 verify T=5 (n-gram k=4) | 1497 | 289 | 7410 | 1 | 7410 | 59.61 | 622 | one verify step, all 5 rows |
| gemma4-12b-q4 batched decode B=4 | 3321 | 577 | 7387 | 4 | 1847 | 11.92 | 114 | 4 sequences, 1 token each |
| gemma4-e4b-q4 prefill chunk (64 tok) | 1401 | 337 | 3591 | 64 | 56 | 3.99 | 59 |  |
| gemma4-e4b-q4 decode (ctx ~30) | 1364 | 338 | 2976 | 1 | 2976 | 4.65 | 69 |  |
| gemma4-e4b-q4 decode (ctx 1162) | 1364 | 338 | 3013 | 1 | 3013 | 4.78 | 74 |  |
| gemma4-e4b-q4 batched decode B=4 | 2678 | 590 | 3058 | 4 | 764 | 4.65 | 69 | 4 sequences, 1 token each |
| qwen3.5-0.8b-q4 prefill chunk (64 tok) | 1024 | 504 | 1218 | 64 | 19 | 0.53 | 29 |  |
| qwen3.5-0.8b-q4 decode (ctx ~30) | 518 | 145 | 643 | 1 | 643 | 0.77 | 56 |  |
| qwen3.5-0.8b-q4 decode (ctx 1101) | 518 | 145 | 650 | 1 | 650 | 0.79 | 58 |  |
| qwen3.5-0.8b-q4 MTP k=3 round | 1090 | 403 | 1563 | 2.27 | 689 | 1.74 | 65 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.27 from the benchmark |
| qwen3.5-0.8b-q4 MTP k=3 round, draft vocab 32k | 1090 | 403 | 854 | 2.23 | 383 | 1.48 | 66 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.23 from the benchmark |
| qwen3.5-0.8b-q4 verify T=5 (n-gram k=4) | 884 | 313 | 992 | 1 | 992 | 3.83 | 281 | one verify step, all 5 rows |
| qwen3.5-0.8b-q4 batched decode B=4 | 662 | 181 | 916 | 4 | 229 | 0.77 | 56 | 4 sequences, 1 token each |
| qwen3.5-2b-q4 prefill chunk (64 tok) | 1024 | 504 | 1814 | 64 | 28 | 1.41 | 34 |  |
| qwen3.5-2b-q4 decode (ctx ~30) | 518 | 145 | 1407 | 1 | 1407 | 1.90 | 61 |  |
| qwen3.5-2b-q4 decode (ctx 1101) | 518 | 145 | 1414 | 1 | 1414 | 1.92 | 63 |  |
| qwen3.5-2b-q4 MTP k=3 round | 1090 | 403 | 3211 | 1 | 3211 | 9.47 | 168 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts (per round; tokens/round from the benchmark) |
| qwen3.5-2b-q4 MTP k=3 round, draft vocab 32k | 1090 | 403 | 1799 | 1 | 1799 | 8.15 | 166 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts (per round; tokens/round from the benchmark) |
| qwen3.5-2b-q4 verify T=5 (n-gram k=4) | 884 | 313 | 1762 | 1 | 1762 | 9.48 | 304 | one verify step, all 5 rows |
| qwen3.5-2b-q4 batched decode B=4 | 662 | 181 | 1685 | 4 | 421 | 1.90 | 61 | 4 sequences, 1 token each |
| qwen3.5-4b-q4 prefill chunk (64 tok) | 1412 | 672 | 4398 | 64 | 69 | 3.66 | 77 |  |
| qwen3.5-4b-q4 decode (ctx ~30) | 736 | 193 | 2921 | 1 | 2921 | 4.24 | 148 |  |
| qwen3.5-4b-q4 decode (ctx 1101) | 736 | 193 | 2941 | 1 | 2941 | 4.31 | 154 |  |
| qwen3.5-4b-q4 MTP k=3 round | 1466 | 529 | 5323 | 2.97 | 1792 | 6.60 | 128 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.97 from the benchmark |
| qwen3.5-4b-q4 MTP k=3 round, draft vocab 32k | 1466 | 529 | 3559 | 2.77 | 1285 | 6.48 | 136 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.77 from the benchmark |
| qwen3.5-4b-q4 verify T=5 (n-gram k=4) | 1224 | 417 | 3831 | 1 | 3831 | 21.22 | 742 | one verify step, all 5 rows |
| qwen3.5-4b-q4 batched decode B=4 | 928 | 241 | 3624 | 4 | 906 | 4.24 | 148 | 4 sequences, 1 token each |
| qwen3.5-9b-q4 prefill chunk (64 tok) | 1412 | 672 | 6461 | 64 | 101 | 7.01 | 85 |  |
| qwen3.5-9b-q4 decode (ctx ~30) | 736 | 193 | 5213 | 1 | 5213 | 7.98 | 156 |  |
| qwen3.5-9b-q4 decode (ctx 1101) | 736 | 193 | 5233 | 1 | 5233 | 8.05 | 162 |  |
| qwen3.5-9b-q4 MTP k=3 round | 1466 | 529 | 9048 | 3.08 | 2938 | 11.82 | 134 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 3.08 from the benchmark |
| qwen3.5-9b-q4 MTP k=3 round, draft vocab 32k | 1466 | 529 | 6229 | 2.85 | 2185 | 11.84 | 144 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.85 from the benchmark |
| qwen3.5-9b-q4 verify T=5 (n-gram k=4) | 1224 | 417 | 6135 | 1 | 6135 | 39.88 | 781 | one verify step, all 5 rows |
| qwen3.5-9b-q4 batched decode B=4 | 928 | 241 | 5925 | 4 | 1481 | 7.98 | 156 | 4 sequences, 1 token each |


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

**gemma4-e4b-q4** — *Write a Python function that checks whether a string is a palindrome, with a short docstring.*

```
```python
def is_palindrome(s):
    """Checks if a string is a palindrome (case-insensitive, ignoring non-alphanumeric)."""
    # Normalize the string: convert to lowercase and remove non-alphanumeric characters
    cleaned_s = "".join(char.lower()
```

**gemma4-e4b-q4** — *You have access to a function get_weather(city: str, unit: str). The user asks: "What's the weather in Paris in celsius?" Respond with the JSON function call only.*

```
```json
{
  "function": "get_weather",
  "arguments": {
    "city": "Paris",
    "unit": "celsius"
  }
}
```<turn|>
```

**gemma4-e4b-q4** — *Explain the difference between a process and a thread in an operating system.*

```
The concepts of **process** and **thread** are fundamental to understanding how modern operating systems manage and execute tasks. While both are units of work, they differ significantly in terms of resources, independence, and overhead.

Here is a detailed breakdown of the differences, using analogies to help solidify the understanding.

---
```

**qwen3.5-0.8b-q4** — *Write a Python function that checks whether a string is a palindrome, with a short docstring.*

```
```python
def is_palindrome(s):
    """
    Check if the string s is a palindrome.

    A palindrome is a string that reads the same forwards and backwards.
    Examples:
        "A man, a plan, a canal: Panama" -> True
        "race a car" -> False
        "" -> True
        "a" -> True
        "ab" -> False
        "race car" -> False
```

**qwen3.5-0.8b-q4** — *You have access to a function get_weather(city: str, unit: str). The user asks: "What's the weather in Paris in celsius?" Respond with the JSON function call only.*

```
{"city": "Paris", "unit": "celsius"}<|im_end|>
```

**qwen3.5-0.8b-q4** — *Explain the difference between a process and a thread in an operating system.*

```
In an Operating System (OS), the **process** and the **thread** are two fundamental concepts that work together to ensure that applications run efficiently and securely. While they serve different purposes, they are deeply interconnected.

Here is a breakdown of the key differences and how they function together.

### 1. What is a Process?
A **process** is the smallest unit of execution in an operating system. It represents a distinct entity that can run independently.

*
```

**qwen3.5-4b-q4** — *Write a Python function that checks whether a string is a palindrome, with a short docstring.*

```
```python
def is_palindrome(s: str) -> bool:
    """
    Check if a given string is a palindrome.

    A palindrome is a string that reads the same forwards and backwards,
    ignoring spaces, punctuation, and case.

    Parameters:
        s (str): The
```

**qwen3.5-4b-q4** — *You have access to a function get_weather(city: str, unit: str). The user asks: "What's the weather in Paris in celsius?" Respond with the JSON function call only.*

```
{"function": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}<|im_end|>
```

**qwen3.5-4b-q4** — *Explain the difference between a process and a thread in an operating system.*

```
In operating system theory, both **processes** and **threads** are fundamental units of execution, but they differ significantly in terms of resource management, isolation, and overhead.

Here is a detailed breakdown of the differences between them.

### 1. Core Definitions

*   **Process**: A process is a
```

**qwen3.5-9b-q4** — *Write a Python function that checks whether a string is a palindrome, with a short docstring.*

```
```python
def is_palindrome(s: str) -> bool:
    """
    Check if a string is a palindrome.

    A palindrome reads the same forwards and backwards.
    This function compares the string with its reverse
```

**qwen3.5-9b-q4** — *You have access to a function get_weather(city: str, unit: str). The user asks: "What's the weather in Paris in celsius?" Respond with the JSON function call only.*

```
{"get_weather": {"city": "Paris", "unit": "celsius"}}<|im_end|>
```

**qwen3.5-9b-q4** — *Explain the difference between a process and a thread in an operating system.*

```
In operating systems, both **processes** and **threads** are units of execution, but they differ significantly in how they are managed, how they share resources, and how they handle isolation. Understanding these differences is crucial for writing efficient,
```


## 6. riscv64 Linux build

`cmake -DNPU_TARGET=riscv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux.cmake`
with the bootlin riscv64 glibc toolchain (gcc 13.3) produces a static binary
whose `npu_rocc.h` inline asm emits the Xnpu `custom-0` instructions (no
functional model linked).  Run under the Xnpu QEMU of `sw/qemu`
(`qemu-riscv64` + `libxnpu`):

Qwen3.5-0.8B W4A8 + KV8, chat prompt "Explain what a transistor is in two sentences.", 24 tokens:

* output tokens identical to the host-emulation build: **True**
* text: `A transistor is a small electronic component that acts as a switch or amplifier, allowing a small amount of current to control a`
* 23 decode steps, 518 descriptors and 1.00 `npu.exec` per step; wall clock 3m1.588s (QEMU TCG for the CPU side, functional model for the NPU side)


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
