# npu-llm — native LLM inference on the edge-LLM SoC NPU

`npu-llm` is a self-contained C++17 inference engine (llama.cpp-style, no
PyTorch) that runs **Qwen3.5** (0.8B / 2B / 4B / 9B: hybrid Gated-DeltaNet +
gated attention, MTP head) and **Gemma 4** (E4B with per-layer embeddings and KV
sharing; 12B dense) on the NPU through the Xnpu instruction set
(`npu/include/npu_isa.h`).  **Every tensor operation is an NPU descriptor**
(block-scaled INT8×INT4/INT8 GEMMs, FP32/BF16 GEMMs, VXU microprograms,
GATHER, COPY2D, P-register ops); the CPU only fills a few token / position
words, sets P-registers and issues **one `npu.exec` per decode step** (or per
speculative round) of a descriptor graph that was captured once.

The same source builds for host emulation (x86-64 / AArch64: the Xnpu
instructions are executed by the functional model `npu/func`) and for riscv64
Linux (real `custom-0` instructions; runs under the Xnpu QEMU of `sw/qemu`).

Validation results, speculative-decoding statistics, descriptors and DRAM
bytes per token: [`reports/validation.md`](reports/validation.md); descriptor
traces for the performance model: [`reports/traces/`](reports/traces/).

## Usage

```bash
# build (host emulation)            -> build/npu-llm, build/npu-llm-convert, build/test_ops
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# build (riscv64 Linux, static, real Xnpu instructions)
cmake -B build/riscv -DNPU_TARGET=riscv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux.cmake \
      -DRISCV_PREFIX=$HOME/opt/riscv64-lp64d--glibc--stable-2024.05-1/bin/riscv64-linux-
cmake --build build/riscv -j
build/riscv/npu-llm ...                   # on the SoC, or: build/qemu/bin/qemu-riscv64 build/riscv/npu-llm ...

# convert a Hugging Face checkpoint (directory with config.json + *.safetensors + tokenizer.json)
build/npu-llm-convert <hf_dir> qwen3.5-4b-q4.npullm --wtype q4            # W4 (lm_head Q8 by default)
build/npu-llm-convert <hf_dir> qwen3.5-4b-bf16.npullm --wtype bf16        # exact (HF checkpoints are bf16)
#   --wtype q4|q8|bf16|f32  --lm-head q4|q8|bf16|f32  --embed bf16|f32  --no-mtp
#   --q4-search (scale grid search)  --q4-qat (recovers the grid of QAT q4_0 checkpoints, e.g. Gemma-4 *-qat-q4_0-unquantized)
#   --q4-gptq q.safetensors (pack precomputed GPTQ blocks: tools/export_gptq.py eval/runs/cache/gptq_<model>.pt q.safetensors)

# generate
build/npu-llm qwen3.5-4b-q4.npullm --prompt "Explain transistors." --chat -n 128
build/npu-llm m.npullm --prompt "..." --chat --spec mtp --k 3             # MTP speculative decoding
build/npu-llm m.npullm --prompt "..." --chat --spec ngram --k 4           # prompt-lookup drafting
build/npu-llm m.npullm --prompts-file p.txt --chat --batch 4 -n 64        # 4 independent sequences
build/npu-llm m.npullm --prompt-ids 760,3712,314 -n 32 --kv bf16          # token ids in, int8/bf16/f32 KV
build/npu-llm m.npullm ... --trace-dir traces/ --json stats.json          # descriptor traces + stats
build/npu-llm m.npullm --serve --spec mtp --k 3                           # multi-turn session: JSON lines on stdin
#   {"append": [ids], "n": 256}  ->  {"gen": [...], "text": ..., stats}; KV caches / DeltaNet state persist
python tools/agent_demo.py --model qwen3.5-9b-q4.npullm --repo Qwen/Qwen3.5-9B   # 2-turn tool-use episode
#   --ctx N (KV capacity)  --chunk N (prefill chunk)  --threads N (host emulation)  --gdn mxu|vxu

# validation against Hugging Face (server; Python env with torch/transformers)
python tools/validate.py --name qwen3.5-4b --repo Qwen/Qwen3.5-4B \
       --exact qwen3.5-4b-bf16.npullm --quant qwen3.5-4b-q4.npullm
build/test_ops                                                              # microprogram unit tests
```

## Architecture

```
 main.cc         CLI: tokenizer, generation modes, validation (--eval-logits), traces, stats
 generate.cc     greedy / MTP speculative / n-gram speculative / batched drivers
 engine.{h,cc}   Engine base: weights, activation buffers, linear layers (FP or block-scaled int GEMM),
                 LM head (+softcap) + argmax, execution / tracing; factory by architecture
 qwen35.cc       Qwen3.5 graphs: Gated DeltaNet (conv, gates, recurrence on the MXU, chunked prefill),
                 gated attention with KV8, SwiGLU MLP, MTP head graphs
 gemma4_engine.cc Gemma 4 graphs: sliding/global attention, PLE, KV sharing, GeGLU, softcap
 graph.{h,cc}    descriptor graphs (capture, labels, finalize, run), Arena, tracing functional model
 convert.cc, gemma4.cc   safetensors -> .npullm converters (fusion, quantisation, layout)
 fileio.{h,cc}   mmap, safetensors reader, .npullm format, Q4/Q8 quantisers, bf16/f16
 tokenizer.{h,cc} byte-level BPE (Qwen) and SentencePiece-BPE (Gemma) from tokenizer.json
 json.{h,cc}     minimal JSON
 tools/          ref_hf.py (HF reference logits), compare.py, validate.py (validation matrix), mtp_ref.py,
                 bench_spec.py (speculation benchmark), divergence.py, collect_traces.sh, trace_summary.py,
                 agent_demo.py + agent_report.py, build_report.py (reports/validation.md)
```

The engine links `sw/libnpu` (`npu_runtime.cc`: resident microprogram table,
`alloc64`; `npu_host.cc` + `npu/func` under host emulation).  New VXU
microprograms are appended to `sw/ucode/npu_ucode.py` (ids `0x300..0x317`,
`NPU_V_*` defines in `npu/include/npu_ucode_lib.h`): fused `rmsnorm_q8`,
`swiglu_q8`, `geglu_q8`, `sigmul(_q8)`, `quant_q8_row` (V cache), `gdn_gate(_log)`,
`gdn_step` (fused VXU recurrence, optional), `gdn_delta_out`, `decay_mask`,
`tri_unit`, `rmsnorm_gated`, `conv2(_silu)` (depthwise causal conv), `softmax_win`
(sliding window), `softmax_dec` / `softmax_pq_dec` / `softmax_pq2_dec` (decode attention), `rmsnorm_add` (post-norm residual), `scale_add`. Loop-invariant scalar math (rsqrt / 1/sum / max shift) of the library norm and softmax programs is computed once per row outside the chunk loops (bit-identical results).  Fused `*_q8`
programs end in exactly the `quant_q8` uop sequence, so they are bit-identical to
op + `QUANT_Q8` (checked by `tests/test_ops.cc`).

### Model file (`.npullm`)

`"NPULLM01" | u64 header length | JSON {config, tensors} | data`, every tensor
4 KiB aligned so the mmap'd file is used in place (unified, virtually addressed
memory: file pages are NPU operands).  Linear weights are `q4` (int4 two's
complement, element 2i in the low nibble, `[N, K/2]` + fp16 block-32 scales
`[N, K/32]`, GGML Q4_0 RTN, `--q4-search`, or GPTQ blocks from the evaluation via `--q4-gptq`), `q8`, `bf16` or `f32`.  The
converter fuses projections that share an input (Qwen attention `q|gate,k,v`,
DeltaNet `qkv|z|a|b`, MLP `gate|up`), transposes the depthwise conv kernel to
`[4][C]`, folds `-exp(A_log)` next to `dt_bias`, keeps norms in f32 and stores
the raw `tokenizer.json`.

### Activations and numerics

The residual stream and all VXU arithmetic are fp32.  With integer weights
every linear layer's input is quantised on the VXU to int8 with one fp16 scale
per 32 elements (fused into the producing norm / activation program) and the
GEMM is block-scaled INT8×INT4 (or INT8×INT8) with fp32 accumulation (W4A8 /
W8A8, exactly the numerics of `eval/npu_numerics.py`).  BF16/F32 weights use
the FP GEMM with fp32 activations.  Residual adds are fused into the
output-projection GEMMs (`ACCUM`, beta = 1).

**KV cache** (`--kv int8|bf16|f32`): int8 K with fp16 scales per 32 elements of
head_dim (quantised by `QUANT_Q8` straight into the cache), int8 V with one fp16
scale per token and head (`quant_q8_row`).  Attention per sequence: Q quantised
→ `S = Q8·K8ᵀ` block-scaled GEMM (GQA through the GEMM batch divisor) →
softmax (causal offset in a P-register) → `P' = P·v_scale[token]` quantised in
blocks of 32 tokens (`QUANT_Q8_PRESCALE`, the per-token V scale folded into P) →
`P'8·V8` INT8 GEMM (V in KN layout).  Decode steps (T = 1) use
`softmax_pq2_dec`: a two-pass mask-free softmax with the V-scale prescale and
P' quantisation fused into one descriptor — the int8 values of a block of
P' = (e/Σe)·v_scale do not depend on 1/Σe, so the second pass quantises e·v_scale
while it accumulates Σe and a short pass over the len/32 block scales applies
1/Σe (≈46 VXU lane-ops per score at long contexts instead of ≈111 for
softmax + QUANT_Q8_PRESCALE).

### Gated DeltaNet on the MXU

State `S[head] ∈ R^{Dk×Dv}` (fp32).  Per decode/verify token, all heads batched:

| step | descriptor |
|---|---|
| `S ← g·S` (per-head decay) | VXU `MUL` (one row of Dk·Dv per head) |
| `[u; p] = [k; q] · S` | FP32 GEMM, M = 2, K = Dk, N = Dv, batch = H_v |
| `δ = β(v − u)`, `o = s·(p + (k·q) δ)` | VXU `gdn_delta_out` (k·q from one `RDOT` for all tokens/heads) |
| `S ← S + k δᵀ` | FP32 GEMM, K = 1, `ACCUM` (beta = 1) |

Prefill uses the **chunked (WY / UT-transform) gated delta rule** in chunks of
power-of-two sizes ≤ 64: cumulative log-decay (`CUMSUM`), decay mask, `M = I +
strictly_lower((kβ)kᵀ ∘ D)` written block-diagonally for all heads, `M⁻¹` by
blocked doubling (log₂C levels × 2 batched GEMMs over all diagonal block
pairs), `U = M⁻¹(vβ)`, `W = M⁻¹(kβ e^{cum})`, `V' = U − W S`,
`o = s((q e^{cum}) S + ((q kᵀ) ∘ D) V')`, `S ← e^{cum_last} S + (k ∘ D_last)ᵀ V'`
(the transposition is an identity GEMM) — ~36 descriptors per 64-token chunk
per layer, all heads batched, state read/written once per chunk.  The causal
depthwise conv keeps a `[3 + T]`-row window per layer (`conv2` + `conv2_silu`
read 2 taps each through the `LD hi` half-row offset).  `--gdn vxu` selects the
older single fused VXU program per token (`gdn_step`) for comparison.

### Command-buffer capture / replay

A step graph (`B` sequences × `T` tokens, mode: prefill / decode / verify /
keep-hidden) is captured once into resident memory and replayed.  Per step the
CPU writes `B·T` token ids and positions (embedding and RoPE rows are fetched by
`GATHER`) and sets P-registers per sequence:

| P-reg | use |
|---|---|
| `LEN` | KV length = GEMM N of `QKᵀ`, softmax / P-quant cols, GEMM K of `PV` (indirect slots 3 / 4) |
| `COFS` | causal offset (f32 bits) for the softmax of T > 1 rows (slot 24) |
| `KW, KSW, VW, VSW` | cache write addresses at the current position; in-stream `ADDR` descriptors advance them by the per-layer stride after every attention layer |
| `ST` | DeltaNet state slot read by the first token (speculative rollback); `ADDR` per layer |
| `CV` | conv-window shift source (rows consumed by the previous step) |

Gemma uses a small per-sequence address table (write position, sliding-window
read start, KV-sharing source) that `LOADR` descriptors load right before use.
Per decode step the CPU therefore executes ~8 `npu.setr` + 1 `npu.exec` +
1 `npu.fence` and reads the argmax token(s).

### Speculative decoding

* **Verify** (`T = k+1` tokens, any number of sequences).  Default: the DeltaNet
  layers run the chunked WY form over the T tokens of each sequence *without*
  updating the state (the corrected values `V'` are causal, so they hold for any
  accepted prefix), one chunk of the next power of two ≥ T rows (a padded row
  only feeds outputs that are discarded: the system is lower-triangular); after
  the CPU has counted each sequence's accepted tokens, one fix-up graph applies
  `S ← e^{cum[n-1]} S + (k ∘ D[n-1,:n])ᵀ V'[:n]` to every layer of every
  sequence, n and the addresses of `e^{cum[n-1]}` / mask row n−1 LOADed per
  sequence from a table (indirect VEC rows / GEMM N, K and row addresses).  The
  state stays in slot 0, so no per-token state slots are allocated.  The conv
  window is shifted by n (`CV`) and the KV length set to `pos + n` (rejected KV
  rows are overwritten later).  The chunked arithmetic is not bit-identical to
  T sequential decode steps: an MTP run can leave greedy decoding at a near-tie
  (0.8B, fp32 state, 3 × 24 tokens: one sequence after 20 tokens).
  Alternative (`--gdn mxu-slots`): token t writes its state into slot t and the
  next step starts from slot n−1 (P-register `ST`), the decode step's
  arithmetic exactly, at five state passes per token instead of three per step
  (the chunk reads the state once: one GEMM of [W ; q e^{cum}] against S, then
  V' = U − X[:T] and o = s X[T:] on the VXU; the fix-up reads and writes it).
* **Batches** (`--batch B --spec mtp`): one verify graph for all B × (k+1) rows
  (more than 7 sequences share one P-register bank and LOAD their attention,
  state and conv registers from a table), one fix-up graph, and one MTP graph
  that drafts for every sequence (`mtp_batch_graph`): 3 `npu.exec` per round
  at any B.
* **MTP** (Qwen3.5): after a verify, one graph runs the MTP layer over all k+1
  verified rows (hidden = main model's final-norm output, tokens = verify argmax;
  its KV entries for every accepted anchor), selects the row of the last
  accepted token (`GATHER` with a CPU-written index), produces draft 1, then
  k−1 chained MTP steps (`ADDR`-advanced KV pointers, drafts feed the next
  embedding `GATHER` directly) — 3 `npu.exec` per round (verify, fix-up, MTP).
  `--draft-vocab N` restricts the draft LM head to the first N token ids (BPE
  ids are in merge order, i.e. roughly by frequency), so a draft does not read
  the whole 248k-row LM head.  Drafts were checked
  token-for-token against `eval/mtp.py`.
* **n-gram** (prompt lookup): longest suffix match (n ≤ 3) in the history.

### Batched decoding

`--batch B` runs B independent sequences (own KV caches / DeltaNet states).
GEMMs see `M = B·T`; attention is per sequence (own lengths); for T = 1 steps
with all sequences at state slot 0 the DeltaNet recurrence / conv descriptors
address all sequences at once (state layout `[layer][slot][seq][head]`).

### Tensor parallelism over NPU tiles

`--tiles T` runs every graph on T NPU tiles (one NPU per hart; `src/tiles.{h,cc}`).  When a graph is
finalised its descriptors are split into one command buffer per tile:

* GEMMs with at least 32 KB of NK weights are divided by output columns (each tile streams its own weight
  slice: aggregate DRAM bandwidth scales with the tiles' ports); otherwise GEMMs with batch ≥ T by batch
  (attention over KV heads, the DeltaNet state over heads; M/N/K may come from P-registers);
* VEC ops whose microprogram never reads the row or batch index (operand selectors 21/23) are divided by
  rows or batch when they are large enough (prefill, batched decode) or sized by P-registers;
* everything else runs on tile 0; SETR / ADDR / LOADR run on every tile so the P-register files stay equal
  (CPU writes go through `nl::psetr`, mirrored to the other tiles before their next run).  Indirect address
  slots of a split op get in-stream `ADDR` fix-ups of their register around it.

Tiles synchronise among themselves with the `WAITR` descriptor (wait until a memory word reaches a
P-register value) and `STORER`: an epoch in P7 is bumped at every barrier, a tile publishes it to its own
flag line and waits for the others' (join before a tile-0 op, fork before a split op, full barrier
between two split ops).  A decode step is still one `npu.exec` per tile, with the CPU out of the loop.
Tile 0 is the calling thread; the others are worker threads pinned to harts 1..T-1 (riscv64 Linux), the
secondary harts (bare metal: `bm_main.cc` hands them to `nl_tile_worker`), or host threads each bound to its
own functional-model NPU (`npu_host_set_tile`).  Splits change no arithmetic: teacher-forced logits are
bit-identical for 1 and 2–4 tiles (Qwen3.5-0.8B decode and prefill, Gemma 4 E4B).  Qwen3.5-9B decode step at
T = 4: 712 descriptors → 129 column-split and 64 batch-split GEMMs, 8 split VEC ops, 455 on tile 0, 386
barriers.  `NL_TILES_VERBOSE=1|2` prints the split per graph / per descriptor.

### Instrumentation

`--trace-dir D` records the prefill and the first decode steps.  Under host
emulation the traced step is executed by a private functional-model instance
whose memory map records the 64-byte lines every descriptor touches.  Each JSON
holds per descriptor: op, label (e.g. `dn.recur`, `attn.qk`, `mlp.gate_up`),
layer, GEMM M/N/K/batch/dtypes, INT/FP MACs, VXU lane-ops (uops × 256 lanes),
the model's stream byte counters and the unique DRAM footprint (`rd`/`wr`);
plus totals and a per-label aggregation.  The CLI reports tokens generated,
descriptors / step, `npu.exec` / step and (from traces) DRAM bytes / step.
