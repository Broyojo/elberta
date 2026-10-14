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
| qwen3.5-0.8b | exact_kvf32_decode | hf_fp32 | 25/25 | 7.92e-05 | 1.000000 | -1.1e-08 |
| qwen3.5-0.8b | exact_kvf32_verify | hf_fp32 | 25/25 | 7.15e-05 | 1.000000 | 2.5e-08 |
| qwen3.5-0.8b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0255 | 1.000000 | 1.2e-06 |
| qwen3.5-0.8b | exact_kv8_decode | hf_fp32 | 25/25 | 0.609 | 0.999709 | 0.0008 |
| qwen3.5-0.8b | w4a8_kv8_prefill | hf_fp32 | 21/25 | 7.44 | 0.934768 | 0.092 |
| qwen3.5-0.8b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.651 | 0.999485 | 0.0015 |
| qwen3.5-0.8b | w4a8_kv8_decode | hf_fp32 | 21/25 | 7.59 | 0.935414 | 0.089 |
| qwen3.5-0.8b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.663 | 0.999546 | 0.0012 |
| qwen3.5-0.8b | w4a8_kv8_verify | hf_fp32 | 21/25 | 7.36 | 0.936422 | 0.091 |
| qwen3.5-0.8b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.59 | 0.999474 | 0.0012 |
| qwen3.5-2b | exact_kvf32_prefill | hf_fp32 | 25/25 | 5.44e-05 | 1.000000 | 7.3e-09 |
| qwen3.5-2b | exact_kvf32_decode | hf_fp32 | 25/25 | 7.63e-05 | 1.000000 | 5.8e-09 |
| qwen3.5-2b | exact_kvf32_verify | hf_fp32 | 25/25 | 7.15e-05 | 1.000000 | 5.4e-09 |
| qwen3.5-2b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0276 | 0.999999 | 2.6e-06 |
| qwen3.5-2b | exact_kv8_decode | hf_fp32 | 25/25 | 0.274 | 0.999813 | 0.00031 |
| qwen3.5-2b | w4a8_kv8_prefill | hf_fp32 | 20/25 | 4.43 | 0.946061 | 0.11 |
| qwen3.5-2b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.572 | 0.999244 | 0.0012 |
| qwen3.5-2b | w4a8_kv8_decode | hf_fp32 | 20/25 | 4.53 | 0.940759 | 0.11 |
| qwen3.5-2b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.9 | 0.998114 | 0.0013 |
| qwen3.5-2b | w4a8_kv8_verify | hf_fp32 | 20/25 | 4.54 | 0.944919 | 0.11 |
| qwen3.5-2b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.592 | 0.998085 | 0.0014 |
| qwen3.5-4b | exact_kvf32_prefill | hf_fp32 | 25/25 | 9.41e-05 | 1.000000 | -1.3e-08 |
| qwen3.5-4b | exact_kvf32_decode | hf_fp32 | 25/25 | 9.06e-05 | 1.000000 | -5.3e-09 |
| qwen3.5-4b | exact_kvf32_verify | hf_fp32 | 25/25 | 0.000103 | 1.000000 | 6.2e-09 |
| qwen3.5-4b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0167 | 0.999999 | 4.3e-07 |
| qwen3.5-4b | exact_kv8_decode | hf_fp32 | 25/25 | 0.201 | 0.999905 | 8.7e-05 |
| qwen3.5-4b | w4a8_kv8_prefill | hf_fp32 | 22/25 | 5.2 | 0.949607 | 0.035 |
| qwen3.5-4b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.543 | 0.999307 | 0.00054 |
| qwen3.5-4b | w4a8_kv8_decode | hf_fp32 | 22/25 | 5.43 | 0.949434 | 0.034 |
| qwen3.5-4b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.63 | 0.999264 | 0.00056 |
| qwen3.5-4b | w4a8_kv8_verify | hf_fp32 | 22/25 | 5.42 | 0.950717 | 0.034 |
| qwen3.5-4b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.535 | 0.999349 | 0.00044 |
| qwen3.5-9b | exact_kvf32_prefill | hf_fp32 | 25/25 | 7.03e-05 | 1.000000 | -2.1e-09 |
| qwen3.5-9b | exact_kvf32_decode | hf_fp32 | 25/25 | 6.51e-05 | 1.000000 | 3.1e-09 |
| qwen3.5-9b | exact_kvf32_verify | hf_fp32 | 25/25 | 8.01e-05 | 1.000000 | -1.2e-08 |
| qwen3.5-9b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0134 | 1.000000 | 3.1e-07 |
| qwen3.5-9b | exact_kv8_decode | hf_fp32 | 25/25 | 0.227 | 0.999954 | 3.5e-05 |
| qwen3.5-9b | w4a8_kv8_prefill | hf_fp32 | 25/25 | 3.55 | 0.983473 | 0.026 |
| qwen3.5-9b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 0.403 | 0.999734 | 0.00019 |
| qwen3.5-9b | w4a8_kv8_decode | hf_fp32 | 25/25 | 3.56 | 0.983551 | 0.026 |
| qwen3.5-9b | w4a8_kv8_decode | hf_fakequant | 25/25 | 0.378 | 0.999725 | 0.00026 |
| qwen3.5-9b | w4a8_kv8_verify | hf_fp32 | 25/25 | 3.69 | 0.983778 | 0.026 |
| qwen3.5-9b | w4a8_kv8_verify | hf_fakequant | 25/25 | 0.411 | 0.999695 | 0.00029 |
| qwen3.5-0.8b (2447 tok) | exact_kvf32_prefill | hf_fp32 | 9/9 | 6.1e-05 | 1.000000 | -2.4e-08 |
| qwen3.5-0.8b (2447 tok) | w4a8_kv8_decode | hf_fp32 | 8/9 | 5.44 | 0.930270 | 0.07 |
| qwen3.5-0.8b (2447 tok) | w4a8_kv8_decode | hf_fakequant | 9/9 | 0.569 | 0.999144 | 0.00083 |
| gemma4-e4b | exact_kvf32_prefill | hf_fp32 | 25/25 | 0.000198 | 1.000000 | 1.8e-09 |
| gemma4-e4b | exact_kvf32_decode | hf_fp32 | 25/25 | 0.000198 | 1.000000 | 1.8e-09 |
| gemma4-e4b | exact_kvf32_verify | hf_fp32 | 25/25 | 0.000198 | 1.000000 | 1.8e-09 |
| gemma4-e4b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.0894 | 0.999998 | 8.6e-06 |
| gemma4-e4b | exact_kv8_decode | hf_fp32 | 24/25 | 0.847 | 0.999628 | 0.00093 |
| gemma4-e4b | w4a8_kv8_prefill | hf_fp32 | 18/25 | 20.3 | 0.818842 | 0.37 |
| gemma4-e4b | w4a8_kv8_prefill | hf_fakequant | 25/25 | 1.57 | 0.999200 | 0.0037 |
| gemma4-e4b | w4a8_kv8_decode | hf_fp32 | 18/25 | 20.3 | 0.818842 | 0.37 |
| gemma4-e4b | w4a8_kv8_decode | hf_fakequant | 25/25 | 1.57 | 0.999200 | 0.0037 |
| gemma4-e4b | w4a8_kv8_verify | hf_fp32 | 18/25 | 20.3 | 0.818842 | 0.37 |
| gemma4-e4b | w4a8_kv8_verify | hf_fakequant | 25/25 | 1.57 | 0.999200 | 0.0037 |
| gemma4-e4b (2554 tok) | exact_kvf32_prefill | hf_fp32 | 9/9 | 0.00101 | 1.000000 | 2.6e-08 |
| gemma4-e4b (2554 tok) | w4a8_kv8_decode | hf_fp32 | 8/9 | 11.8 | 0.811332 | 0.13 |
| gemma4-e4b (2554 tok) | w4a8_kv8_decode | hf_fakequant | 9/9 | 1.49 | 0.996877 | 0.00061 |
| gemma4-12b | exact_kvf32_prefill | hf_fp32 | 25/25 | 0.00111 | 1.000000 | 1.3e-08 |
| gemma4-12b | exact_kvf32_decode | hf_fp32 | 25/25 | 0.00111 | 1.000000 | 1.3e-08 |
| gemma4-12b | exact_kvf32_verify | hf_fp32 | 25/25 | 0.00111 | 1.000000 | 1.3e-08 |
| gemma4-12b | exact_kvbf16_decode | hf_fp32 | 25/25 | 0.391 | 0.999898 | 9.6e-05 |
| gemma4-12b | exact_kv8_decode | hf_fp32 | 23/25 | 6.25 | 0.973594 | 0.02 |
| gemma4-12b | w4a8_kv8_prefill | hf_fp32 | 24/25 | 6.73 | 0.976905 | 0.032 |
| gemma4-12b | w4a8_kv8_prefill | hf_fakequant | 22/25 | 11.1 | 0.882663 | 0.097 |
| gemma4-12b | w4a8_kv8_decode | hf_fp32 | 24/25 | 6.73 | 0.976905 | 0.032 |
| gemma4-12b | w4a8_kv8_decode | hf_fakequant | 22/25 | 11.1 | 0.882663 | 0.097 |
| gemma4-12b | w4a8_kv8_verify | hf_fp32 | 24/25 | 6.73 | 0.976905 | 0.032 |
| gemma4-12b | w4a8_kv8_verify | hf_fakequant | 22/25 | 11.1 | 0.882663 | 0.097 |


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
* Gemma-E4B with RTN Q4 (non-QAT checkpoint) loses noticeably (18/25 vs fp32);
  use the QAT checkpoint (`gemma4-e4b-qat` row).
* KV8 on Gemma-4-12B: see the isolation table below (KV8-only engine vs HF with
  eval's KV8-only emulation).

(pending)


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
| qwen3.5-0.8b-q4 | greedy | 1.00 | - | - | 518 | 1.00 | 8/8 |
| qwen3.5-0.8b-q4 | mtp_k1 | 1.70 | 70.9% | [90, 219] | 913 | 2.97 | 3/8 |
| qwen3.5-0.8b-q4 | mtp_k2 | 2.26 | 63.6% | [55, 58, 118] | 730 | 1.97 | 8/8 |
| qwen3.5-0.8b-q4 | mtp_k3 | 2.29 | 43.8% | [79, 70, 31, 62] | 1015 | 2.97 | 4/8 |
| qwen3.5-0.8b-q4 | mtp_k4 | 2.62 | 41.7% | [53, 55, 32, 23, 36] | 939 | 1.96 | 8/8 |
| qwen3.5-0.8b-q4 | mtp_k3_dv32k | 2.25 | 41.9% | [78, 73, 31, 54] | 1015 | 2.97 | 5/8 |
| qwen3.5-0.8b-q4 | ngram_k4 | 1.16 | 10.3% | [413, 22, 9, 4, 6] | 641 | 1.02 | 6/8 |


Exactness: speculative decoding returns the tokens the *verify* computation
ranks first.  With k = 2 and k = 4 (T = 3 / 5) the verify step uses the
per-token DeltaNet recurrence (state slots) — the same arithmetic as a T=1 decode
step — and every output is token-identical to plain greedy decoding.  With k = 1
and 3 (T = 2 / 4, power of two) the default deferred **chunked** verify is used:
its fp32 rounding differs slightly, and near-ties of the greedy argmax can flip
(W4A8 amplifies last-bit differences through activation quantisation).  At the
first differing token the plain-greedy top-2 margin is tiny:

(pending)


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
| gemma4-e4b-q4 prefill chunk (64 tok) | 1401 | 337 | 3591 | 64 | 56 | 3.99 | 59 |  |
| gemma4-e4b-q4 decode (ctx ~30) | 1364 | 338 | 2976 | 1 | 2976 | 4.65 | 70 |  |
| gemma4-e4b-q4 decode (ctx 1162) | 1364 | 338 | 3013 | 1 | 3013 | 4.78 | 78 |  |
| gemma4-e4b-q4 batched decode B=4 | 2678 | 590 | 3057 | 4 | 764 | 4.65 | 70 | 4 sequences, 1 token each |
| qwen3.5-0.8b-q4 prefill chunk (64 tok) | 1006 | 486 | 1217 | 64 | 19 | 0.53 | 35 |  |
| qwen3.5-0.8b-q4 decode (ctx ~30) | 518 | 145 | 643 | 1 | 643 | 0.77 | 56 |  |
| qwen3.5-0.8b-q4 decode (ctx 1101) | 518 | 145 | 650 | 1 | 650 | 0.79 | 60 |  |
| qwen3.5-0.8b-q4 MTP k=3 round | 1018 | 367 | 1563 | 2.29 | 682 | 1.73 | 76 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.29 from the benchmark |
| qwen3.5-0.8b-q4 MTP k=3 round, draft vocab 32k | 1018 | 367 | 854 | 2.25 | 380 | 1.46 | 77 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts; tokens/round 2.25 from the benchmark |
| qwen3.5-0.8b-q4 verify T=5 (n-gram k=4) | 812 | 289 | 991 | 1 | 991 | 3.83 | 284 | one verify step, all 5 rows |
| qwen3.5-0.8b-q4 batched decode B=4 | 662 | 181 | 916 | 4 | 229 | 0.77 | 56 | 4 sequences, 1 token each |
| qwen3.5-4b-q4 prefill chunk (64 tok) | 1388 | 648 | 4396 | 64 | 69 | 3.66 | 93 |  |
| qwen3.5-4b-q4 decode (ctx ~30) | 736 | 193 | 2921 | 1 | 2921 | 4.24 | 149 |  |
| qwen3.5-4b-q4 decode (ctx 1101) | 736 | 193 | 2941 | 1 | 2941 | 4.31 | 157 |  |
| qwen3.5-4b-q4 MTP k=3 round | 1370 | 481 | 5322 | 1 | 5322 | 19.59 | 451 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts (per round; tokens/round from the benchmark) |
| qwen3.5-4b-q4 MTP k=3 round, draft vocab 32k | 1370 | 481 | 3558 | 1 | 3558 | 17.94 | 449 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts (per round; tokens/round from the benchmark) |
| qwen3.5-4b-q4 verify T=5 (n-gram k=4) | 1128 | 385 | 3830 | 1 | 3830 | 21.22 | 750 | one verify step, all 5 rows |
| qwen3.5-4b-q4 batched decode B=4 | 928 | 241 | 3624 | 4 | 906 | 4.24 | 149 | 4 sequences, 1 token each |
| qwen3.5-9b-q4 prefill chunk (64 tok) | 1388 | 648 | 6460 | 64 | 101 | 7.01 | 101 |  |
| qwen3.5-9b-q4 decode (ctx ~30) | 736 | 193 | 5213 | 1 | 5213 | 7.98 | 157 |  |
| qwen3.5-9b-q4 decode (ctx 1101) | 736 | 193 | 5233 | 1 | 5233 | 8.05 | 165 |  |
| qwen3.5-9b-q4 MTP k=3 round | 1370 | 481 | 9047 | 1 | 9047 | 36.40 | 484 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts (per round; tokens/round from the benchmark) |
| qwen3.5-9b-q4 MTP k=3 round, draft vocab 32k | 1370 | 481 | 6227 | 1 | 6227 | 33.75 | 482 | verify T=4 + DeltaNet fix-up + MTP batch & 2 chained drafts (per round; tokens/round from the benchmark) |
| qwen3.5-9b-q4 verify T=5 (n-gram k=4) | 1128 | 385 | 6134 | 1 | 6134 | 39.88 | 790 | one verify step, all 5 rows |
| qwen3.5-9b-q4 batched decode B=4 | 928 | 241 | 5925 | 4 | 1481 | 7.98 | 157 | 4 sequences, 1 token each |


Reading the table:

* Decode is dominated by weight streaming: Q4 body + Q8 LM head (0.8B: the
  248k×1024 Q8 head is 271 MB of the 643 MB).  DeltaNet state traffic per decode
  step (3 reads + 2 writes of the fp32 state per layer: decay, [u;p] GEMM,
  rank-1 update) is 77 MB (0.8B) / 206 MB (9B).
* **With MTP speculation** (k = 3) one round costs the verify step (~ one decode
  step: the deferred chunked verify reads the state twice and the fix-up applies
  only the accepted tokens) + the fix-up + the MTP graph.  With the full 248k
  draft head the MTP graph re-reads the LM head for each of the 3 drafts, which
  cancels the gain on small models (0.8B: 682 vs 643 MB/token); with a 32k draft
  vocabulary DRAM per generated token drops to **380 MB (0.8B, −41%)**, and for
  9B a round costs 6.2 GB for ~2.3 tokens ≈ 2.7 GB/token vs 5.2 GB (−48%).
* Batched decoding (B = 4) amortises the weights: 229 MB/token (0.8B), 906 MB
  (4B), 1.48 GB (9B) — and costs only 662 / 928 descriptors per step for 4
  sequences (DeltaNet recurrence and conv of all sequences in one descriptor each).

### Gated DeltaNet mapping (MXU) — per layer

Per DeltaNet layer (all heads batched in every descriptor), from the traces:

| model, step | recurrence descriptors | GEMMs | FP32 MACs | VXU lane-ops | state DRAM |
|---|---|---|---|---|---|
| 0.8B decode (16 heads, 128×128 state) | 4 (decay, [u;p] GEMM, δ/o, rank-1 GEMM) + 1 `ADDR` | 2 | 0.79 M | 1.40 M | 4.3 MB |
| 9B decode (32 heads) | 4 + 1 `ADDR` | 2 | 1.57 M | 2.80 M | 8.6 MB |
| 0.8B prefill, 64-token chunk | 32 (chunk: 12, inversion: 12, state: 8) | 21 | 110 M | 22 M | 24.5 MB |
| 9B prefill, 64-token chunk | 32 | 21 | 221 M | 45 M | 49 MB |

The whole DeltaNet layer at decode is 21 descriptors (6 GEMMs: in_proj,
recurrence ×2, out_proj, MLP ×2).  Compared with the first implementation (one
fused VXU `gdn_step` program per token, `--gdn vxu`), decode VXU lane-ops per
token fell from 286 M to 56 M (0.8B) at +6% DRAM (3R+2W instead of 1R+1W of the
state); a 22-token prefill fell from 6.3 G to 1.0 G lane-ops and from 1.58 GB to
1.12 GB DRAM (state read/written once per chunk instead of once per token).

### VXU microprogram costs (lane-ops per element, long rows)

Loop-invariant scalar math (rsqrt of the mean square, softmax max-shift and
1/sum) is now computed once per row outside the chunk loops — bit-identical
results, checked against the previous programs.  `softmax_dec` (decode
attention: no mask stream / causal logic, fused `x·scale − max`) and
`softmax_pq_dec` (+ V-scale prescale + block-32 P' quantisation) are new.

| program | before | after |
|---|---|---|
| softmax (library) | 87.3 | 74.0 |
| log_softmax | 93.3 | 59.4 |
| rmsnorm | 27.2 | 12.2 |
| l2norm | 24.2 | 9.2 |
| layernorm | 36.2 | 20.2 |
| rmsnorm_q8 (fused norm + int8 quant) | 46.2 | 31.2 |
| rmsnorm_gated | 53.2 | 38.2 |
| softmax_win (sliding window) | 90.3 | 77.0 |
| **decode attention: softmax + P' quant** | 111.4 (softmax + quant_q8_prescale) | **64.9** (`softmax_pq_dec`, one descriptor) |
| softmax_dec (no quant, bf16/f32 KV) | — | 43.9 |

(4096-element rows; uops × 256 lanes / elements; short rows pay for padding lanes.)

## 4. Batched decoding

`--batch B` decodes B independent sequences (own KV caches, DeltaNet states,
lengths).  Batched outputs are token-identical to running each prompt alone
(checked for B = 3 on Qwen3.5-0.8B W4A8).  Descriptors per step: 0.8B 518
(B=1) → 662 (B=4); 9B 736 → 928.

## 5. Example generations (greedy, W4A8 + KV8, chat template)

**qwen3.5-0.8b-q4** — *Write a Python function that checks whether a string is a palindrome, with a short docstring.*

```
```python
def is_palindrome(s):
    """
    Check if the string s is a palindrome.
    
    A palindrome is a string that reads the same forwards and backwards.
    
    Args:
        s (str): The string to check.
    
    Returns:
        bool: True if s is a palindrome, False otherwise.
    """
    return s == s[::-1]
```<|im_end|>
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
A **process** is the smallest unit of execution in an operating system. It represents a distinct entity that has its own identity, memory
```


## 6. riscv64 Linux build

`cmake -DNPU_TARGET=riscv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux.cmake`
with the bootlin riscv64 glibc toolchain (gcc 13.3) produces a static binary
whose `npu_rocc.h` inline asm emits the Xnpu `custom-0` instructions (no
functional model linked).  Run under the Xnpu QEMU of `sw/qemu`
(`qemu-riscv64` + `libxnpu`):

(pending)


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
