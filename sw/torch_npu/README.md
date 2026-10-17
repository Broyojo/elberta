# torch_npu — PyTorch backend for the edge-LLM SoC NPU

`import torch_npu` registers a PyTorch device **`npu`** (the `PrivateUse1`
backend, renamed) that executes ATen operators on the SoC's NPU through the
Xnpu instruction set (`npu/include/npu_isa.h`).  On x86-64/AArch64 hosts the
instructions are emulated by the functional model (`npu/func`), so the whole
stack — including Hugging Face LLMs — runs and is tested on a laptop; on
riscv64 Linux the same code issues the real custom-0 instructions.

```python
import torch, torch_npu
m = AutoModelForCausalLM.from_pretrained(..., attn_implementation="sdpa").to("npu")
out = m.generate(ids.to("npu"), max_new_tokens=32)
torch_npu.stats()            # per native op: calls, descriptors, DMA bytes, MACs (from the NPU perf counters)
torch_npu.fallback_stats()   # ops that ran in the zero-copy CPU fallback
torch_npu.quantize_model_(m) # nn.Linear -> Q4Linear (W4A8 on the NPU)
```

## Architecture

```
 PyTorch dispatcher (device "npu" = PrivateUse1)
   |-- sw/torch_npu/csrc/device.cpp    allocator, device guard, hooks, empty/view/as_strided/resize_/set_,
   |                                   copy_ (COPY2D / VEC), fill_/zero_
   |-- sw/torch_npu/csrc/ops.cpp       native kernels: elementwise, reductions, softmax, layer norm,
   |                                   mm/bmm/addmm/baddbmm/mv/dot/addr, embedding/index_select, cat, SDPA
   |-- sw/torch_npu/csrc/custom.cpp    npu:: ops: linear_w4a8, quantize_q4, rms_norm
   |-- sw/torch_npu/csrc/fallback.cpp  zero-copy boxed CPU fallback for every other op + accounting
   v
 sw/libnpu  (plain C++17, no PyTorch; usable from the bare-metal/Linux C runtime)
   |-- npu_kernels.{h,cc}   strided-view (TV) kernels -> descriptors (ND coalescing, broadcasting,
   |                        GEMM layouts, GQA SDPA, W4A8, GATHER, COPY2D)
   |-- npu_runtime.{h,cc}   command buffers (npu.exec + npu.fence), resident microprogram library,
   |                        scratch/constant memory, perf counters
   |-- npu_rocc.h           Xnpu instructions: inline asm on RISC-V, prototypes elsewhere
   |-- npu_host.cc          host emulation of npu_rocc.h by the functional model (identity memory)
   v
 npu.exec of 128-byte descriptors in ordinary memory  (functional model or the NPU)
```

**Memory.** npu tensors are 64-byte aligned ordinary host allocations (the
SoC's memory is unified, coherent and virtually addressed; the NPU walks the
CPU page tables).  `copy_` between `cpu` and `npu` is a plain memory copy (done
by the NPU's COPY2D/VEC engines); descriptors carry `tensor.data_ptr()`
directly.  Even CPU 0-dim scalar tensors are passed to the NPU as broadcast
(stride-0) streams.

**Execution.** Each native op builds a command buffer (`npurt::Cmd`), issues it
with one `npu.exec` and waits with `npu.fence`; descriptors in a stream run in
order, so multi-descriptor ops (e.g. SDPA = GEMM, softmax, GEMM per batch) need
no barriers.  Because every op ends in a fence, the CPU may touch any result
immediately (device guard / streams / events are trivial).  Kernel temporaries
must outlive the submit (the NPU reads them asynchronously on hardware).

**Microprograms.** `npurt::uprog(fn)` copies every program of
`npu/include/npu_ucode_lib.h` into one resident, 64-byte aligned table padded to
`NPU_UPROG_MAX` uops (the VXU fetches a fixed 1 KiB) and VEC descriptors point
slots 30-31 at it.

**Layout mapping (VEC).** For elementwise ops the output and up to three
inputs are viewed with the output's shape (broadcast = stride 0); size-1 dims
are dropped, dims are ordered by output stride, and adjacent dims that are
contiguous for *all* operands are merged.  The innermost dim becomes `cols`
(column stride in elements), the next `rows` (row stride, bytes), the next the
descriptor batch (batch stride, bytes) and the rest a loop of descriptors.
Row programs (reductions, softmax, norms, cumsum) take the reduced dim as
`cols`; several reduced dims are merged when contiguous, otherwise the input is
first permuted into a contiguous scratch buffer.

**GEMM.** FP GEMM (sequential fp32 FMA) for f32/bf16/f16: A needs unit stride
along K, B is used in NK layout when its K stride is 1 (`x @ W.t()`, i.e.
`nn.Linear`) and KN layout when its N stride is 1, otherwise operands are
compacted; batch strides of 0 express broadcasting; row bias is passed as the
descriptor's fp32 bias (scaled by beta via VEC when needed), other `addmm`
inputs via `beta*C` accumulate mode.  SDPA (`_scaled_dot_product_fused_attention_overrideable`,
selected through the PrivateUse1 `_fused_sdp_choice` stub) = per batch: GEMM
`S = scale*QK^T` with the GEMM batch divisor implementing GQA, VEC softmax with
additive mask stream and top-left causal mask, GEMM `O = PV` (KN layout).

**W4A8.** `npu::linear_w4a8(x, qweight, scales, bias)`: activations are
quantised on the VXU (`QUANT_Q8`: int8 + fp16 scale per 32 elements), then one
block-scaled INT8×INT4 GEMM with fp32 accumulation writes the output in x's
dtype.  Weight format (`torch_npu.quantize_weight_q4`, `npu::quantize_q4`):
`qweight` uint8 `[N, ceil(K/2)]`, element 2i in the low nibble (two's complement
int4), `scales` fp16 `[N, ceil(K/32)]`, Q4_0-style symmetric blocks
(scale = signed max / -8).  `torch_npu.Q4Linear` / `torch_npu.quantize_model_(model,
skip=("lm_head",))` swap `nn.Linear` modules.  The CPU (CompositeExplicitAutograd)
kernel of `linear_w4a8` is a scalar reference with the same arithmetic.

### Zero-copy CPU fallback

Every op without a native kernel goes to one boxed fallback
(`TORCH_LIBRARY_IMPL(_, PrivateUse1)`), and every native kernel defers to it
for cases it does not support (integer arithmetic, unsupported dtypes or
layouts, ...).  Instead of copying (`at::native::cpu_fallback`), it

1. re-wraps every npu tensor argument as a CPU tensor over the **same bytes**
   (one CPU alias `StorageImpl` per npu storage, whose `DataPtr` context holds a
   reference to the npu storage — aliasing between arguments is preserved, so
   CPU overlap checks and in-place semantics are exact); `Device` arguments
   (factory functions) are rewritten to `cpu`;
2. calls the CPU kernel;
3. maps results back without copying: results living in an alias storage
   (views) get the original npu storage; fresh CPU results are adopted as npu
   storage (the npu `DataPtr` keeps the CPU storage alive); in-place/out=
   returns are the original npu tensor objects, and if the CPU kernel resized
   them (storage reallocation) the npu storage adopts the new memory and the
   tensor metadata is synced.

This is legal only because CPU and NPU share coherent memory, and it means the
backend is functionally complete (autograd, RNG ops, linalg, FFT, convolution,
indexing ...) from day one, with native kernels as an optimisation.
`convolution(_backward)` is routed to the fallback explicitly because its
composite kernel would call the `*_overrideable` stubs for a non-CPU/CUDA device.

### Accounting and traces

`run()` reads the NPU performance counters (`npu.perf`: descriptors, DMA bytes
read/written, INT MACs, FP MACs, VXU lane-ops) before and after each command
buffer; `torch_npu.stats()` returns them per ATen/npu op, and
`torch_npu.fallback_stats()` counts fallback calls per op (`torch_npu.reset_stats()`).
Under host emulation `with torch_npu.trace(records): ...` additionally records
one entry per executed descriptor (op, opcode, VEC fn, M/N/K/batch, bytes,
MACs) for the perf model.  `torch_npu.set_native_enabled(False)` /
`torch_npu.disable_op("aten::mm")` route ops to the fallback for A/B checks.

## Native operators

| area | ATen / npu ops | descriptors |
|---|---|---|
| elementwise | add/sub (alpha), rsub, mul, div, maximum, minimum, gt/lt/ge/le/eq/ne (Tensor, Scalar), where, masked_fill_, clamp/clamp_min/clamp_max, pow(Tensor, {±1, 2, 3, ±0.5, 0}); exp, log, sqrt, rsqrt, reciprocal, tanh, sigmoid, silu, gelu (erf/tanh), relu, softplus, abs, neg, sin, cos, erf, floor, trunc — functional, in-place and out= | VEC (library programs) |
| reductions | sum, mean, amax, amin, max/min (dim and full), argmax, argmin, prod, var, std, linalg_vector_norm (1, 2, inf), cumsum | VEC row programs |
| normalisation | _softmax, _log_softmax, native_layer_norm (+ mean/rstd via the `lnstats` program), npu::rms_norm | VEC |
| matmul | mm(.out), bmm, addmm, baddbmm, mv, dot, addr (RANK1 program); `linear`/`matmul` decompose onto these | GEMM (FP) / VEC |
| attention | scaled_dot_product_attention (fused overrideable path, GQA, bool/float masks, causal) | GEMM + VEC + GEMM |
| quantised | npu::linear_w4a8 | VEC QUANT_Q8 + GEMM INT8×INT4 |
| data movement | copy_ (incl. dtype casts where exact), cat, embedding, index_select, fill_, zero_, clone/contiguous/to (via copy_) | COPY2D, VEC, GATHER |

Numerics: the VXU computes in fp32 lanes (transcendentals are microcoded, ~1e-6
relative); integer tensors are only moved/compared where the fp32 lanes are
exact (I8/U8/bool; I32/I64 arithmetic goes to the fallback).  bf16/f16 results
are rounded once from fp32.

## Coverage and results

* `tests/test_kernels.py`, `tests/test_coverage_e2e.py`: 134 tests — every
  native kernel vs the CPU result (fp32 rtol/atol 1e-5 for transcendentals, bf16
  1.6e-2/1e-2) and an assertion that the op really ran natively; plus a quick
  OpInfo subset and a tiny random Qwen3 model generating identical tokens on
  `npu` and `cpu`.  `make -C sw/libnpu test` tests the torch-free library.
* OpInfo sweep (`tests/opinfo_sweep.py`, all `op_db` entries, samples compared
  with CPU) — see `reports/opinfo_coverage.md`:

| dtype | op_db entries | tested | native | mixed | fallback | fail | skip | pass rate |
|---|---|---|---|---|---|---|---|---|
| float32 | 703 | 678 | 235 | 118 | 325 | 0 | 25 | 100.0% |
| bfloat16 | 703 | 552 | 224 | 87 | 241 | 0 | 151 | 100.0% |

  *native*: all samples pass with NPU descriptors and no CPU fallback (includes
  pure view/metadata ops); *mixed*: NPU kernels plus fallback; *fallback*: only
  the zero-copy CPU fallback.  Sparse COO and compressed (CSR/CSC/BSR/BSC) tensors live on `npu` as
  containers of npu index/value tensors and run through the same fallback (`to_sparse`,
  `sparse.mm.reduce`, `sparse.sampled_addmm`, which failed before that).  For bf16, one
  `addr` sample differs from the CPU result but is closer to the float64 value
  (the CPU kernel rounds to bf16 after each sub-operation); the harness accepts
  such low-precision mismatches only if the NPU is at least as accurate.

* End-to-end (`tests/e2e_llm.py`, `reports/e2e_Qwen3.5-0.8B.md`): Qwen3.5-0.8B
  (hybrid Gated-DeltaNet / attention model) greedy-decodes on `npu`.

  | run (32 greedy tokens) | tokens equal to CPU | teacher-forced top-1 agreement / logits |
  |---|---|---|
  | fp32 npu vs CPU fp32 | 32/32 | 32/32, max abs logit diff 4.9e-5 |
  | bf16 npu vs CPU bf16 | diverges at token 4 (CPU top-2 margin there: 0.125 = 1 bf16 ulp) | 30/32 (both disagreements at margins <= 0.125), min cosine 0.99986 |
  | W4A8 npu vs CPU reference of the same W4A8 model | 32/32 | 32/32, min cosine 0.9995 |
  | W4A8 npu vs CPU bf16 (quantisation effect) | 0/32 (first token differs) | 25/32, min cosine 0.948 |

  Per decode step (bf16): ~2,000 NPU descriptors, 1.76 GB read (1.5 GB of it
  GEMM weights incl. the tied 254M-parameter lm_head), 0.75 G FP MACs, 22 CPU
  fallback calls (`convolution` of the Gated-DeltaNet short conv and a few int64
  copies).  W4A8: 186 `npu::linear_w4a8` calls/step read 281 MB (0.50 G INT
  MACs) instead of ~1 GB of bf16 weights.  Full per-step tables and per-op
  breakdowns are in the report.

## Building

Host emulation (macOS arm64, Linux x86-64/AArch64), from the repo root:

```bash
python sw/ucode/npu_ucode.py                   # (re)generate npu/include/npu_ucode_lib.h if the ucode changed
pip install -e sw/torch_npu --no-build-isolation      # or: cd sw/torch_npu && python setup.py build_ext --inplace
cd sw/torch_npu && python -m pytest -q tests
python tests/opinfo_sweep.py --dtype float32,bfloat16 --jobs 8
python tests/e2e_llm.py --model Qwen/Qwen3.5-0.8B --tokens 32
```

The functional model sources are compiled into the extension with
`-ffp-contract=off` (required for its bit-exactness).  OpenMP: on Linux
`-fopenmp`; on macOS the extension is compiled with Homebrew libomp headers
but not linked against an OpenMP runtime — the `__kmpc_*` symbols bind to the
libomp already loaded by PyTorch (two runtimes in one process abort).  Set
`NPU_OPENMP=0` to build single-threaded.  PyTorch 2.14 headers require C++20.

riscv64 Linux (real Xnpu instructions): `NPU_TARGET=riscv pip install -e sw/torch_npu`
(auto-selected on a riscv64 machine) builds without `npu_host.cc` and the
functional model; `npu_rocc.h` then emits the custom-0 instructions inline and
`npu_host.h` stubs out the emulation-only hooks (no descriptor trace; per-op
statistics still come from the hardware perf counters).  The torch-independent
runtime and kernels build as a static library for C programs with
`make -C sw/libnpu` (host emulation) or `make -C sw/libnpu CROSS=riscv64-linux-gnu-`.

## Known gaps

* Sparse layouts run only through the CPU fallback (no native sparse NPU kernels).
* Integer arithmetic/reductions run in the CPU fallback (the VXU lanes are fp32).
* SDPA backward (and dropout) use the math path; the fused path is inference only.
* Fully masked softmax rows give NaN like PyTorch (`softmax_nanrow` program);
  fully masked rows inside the fused SDPA give 0.
* The package name `torch_npu` collides with Huawei Ascend's extension; Hugging
  Face transformers detects it, so `torch_npu.npu_fusion_attention` exists as a
  stub and models must use `attn_implementation="sdpa"`.  Do not install both.
* Execution is synchronous per op (exec + fence); asynchronous command
  submission, kernel fusion and a caching allocator are future work.

## Findings in the ISA / functional model / microcode

1. `sw/ucode/npu_ucode.py` `emit_header()` wrote `#define NPU_V_QUANT_Q8_PRESCALE 0x262`
   while the table entry is `0x200 | NPU_V_QUANT_Q8 = 0x264` — fixed (now derived from the id).
2. The VXU always fetches `NPU_UPROG_MAX` (128) uops = 1 KiB from the program
   address (`npu/func/npusim_vec.cpp`, `mem_->ptr(pa, NPU_UPROG_MAX * 8)`), but the
   `npu_uprog_*` arrays in `npu_ucode_lib.h` are only `len` uops long, so pointing a
   descriptor at a header array reads past it.  The runtime keeps padded copies.
3. `npu_d_gemm()` (`sw/libnpu/npu_desc.h`) maps `alpha == 0 && beta == 0` to
   `alpha = 1`, so alpha = 0 cannot be expressed; the runtime overwrites slot 28.
4. VEC lanes are fp32 only: I32/I64 elementwise/reductions are exact only below
   2^24, so integer arithmetic stays on the CPU (an integer lane mode would cover
   index/mask bookkeeping in LLM code).
5. The `softmax` program returns 0 for rows whose logits are all -inf; PyTorch
   returns NaN.  Added program `softmax_nanrow` (id 0x101) for `aten::_softmax`;
   also added `lnstats` (0x100: per-row mean and rstd with the layernorm
   arithmetic) for `native_layer_norm`'s extra outputs.  Both are new programs;
   no existing uop/program changed.
6. VEC byte counters: `bytes_rd = ld_elems * esize(dt0)` (`npusim_vec.cpp`),
   i.e. loads from streams 1/2 are counted with stream 0's element size, and the
   lane-op counter includes padding lanes of partial 256-lane chunks (short rows
   look expensive).
7. Descriptor strides are 32-bit (GEMM `ld*`/batch strides unsigned, VEC row
   strides signed int32, COPY2D/GATHER strides unsigned): views with >= 2-4 GiB
   strides or negative GEMM strides fall back.  GATHER has no bounds check (the
   runtime validates indices on the CPU).
8. `LAYERNORM` multiplies by stream 1 unconditionally (absent stream = 0), so the
   runtime passes a resident 1.0 constant (stride-0 stream) when there is no weight.
