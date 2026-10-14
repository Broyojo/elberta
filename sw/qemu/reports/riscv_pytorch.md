# PyTorch on RISC-V Linux with the real Xnpu instructions (QEMU linux-user)

Date: 2026-10-14.  Host: EIC server `<eda-server>` (4x Xeon Gold 6148, 160 hw
threads, RHEL 8.10, shared with other jobs: load average 85-185 during the runs).
Everything below was run with the scripts in `sw/qemu` (see `../README.md`).

## Summary

* `qemu-riscv64` 11.1.2 + `patches/qemu-11.1.2-xnpu.patch` decodes RISC-V
  custom-0 and executes the seven Xnpu instructions with the NPU functional model
  (`npu/func`) on the guest process' virtual memory.  With the decoder disabled
  (`QEMU_XNPU=0`) every NPU binary dies with SIGILL — the riscv64 binaries really
  issue the instructions (no functional model inside them: `NPU_TARGET=riscv`).
* Userspace: Debian sid riscv64 with the **prebuilt Debian `python3-torch`
  2.12.1** (Python 3.14.8, `python3-transformers` 5.12.1).  `libnpu` and the
  `torch_npu` extension were compiled natively inside it (Debian g++ 16).
* `test_libnpu`: pass.  `torch_npu` kernel tests: **131/132 pass** (+1 deselected,
  host-only trace hook); the one failure is a less accurate riscv64 *CPU
  reference* (fp16 `sub(alpha=3)`), the NPU result is the correctly rounded one.
  OpInfo subset (26 ops) and the tiny-Qwen3 generate test pass.
* **Bit-exactness**: 27 native kernels (fp32/bf16 GEMM, linear, softmax, norms,
  transcendentals, SDPA-GQA, embedding, cumsum, W4A8) produce byte-identical
  outputs and identical descriptor counts on riscv64 (real instructions) and in
  host emulation on macOS arm64 (torch 2.14.1).
* **Qwen3.5-0.8B on device `npu`, 32 greedy tokens** (with transformers 5.19.0,
  the version of the host run): bf16 tokens **32/32 identical** to the host
  emulation run, and every one of the 32 generation steps issued exactly the
  same NPU work (descriptors, DMA bytes, MACs, VXU lane-ops, CPU fallbacks) as on
  the host.  W4A8: 32/32 identical, all steps identical.  fp32: 32/32 identical
  to both the host npu and the host CPU tokens.
* The W4A8 e2e process executed 1,165,948 Xnpu instructions (64,774 `npu.exec`
  of 73,194 descriptors: 6,476 GEMM, 60,550 VEC, 32 GATHER, 6,136 COPY2D), counted
  by QEMU (table below); 78 s of its 18 min were spent inside the NPU model, the
  rest is emulated CPU work.

## Versions

| component | version |
|---|---|
| QEMU | 11.1.2 (`https://download.qemu.org/qemu-11.1.2.tar.xz`) + `patches/qemu-11.1.2-xnpu.patch`, `riscv64-linux-user`, static-pie, built in a Debian trixie container (gcc 14), default CPU `max` |
| NPU model in QEMU | `npu/func` (`npusim.cpp`, `npusim_vec.cpp`) + `xnpu/xnpu_glue.cc`, `-O3 -march=native -ffp-contract=off -fopenmp` |
| rootfs | `docker.io/library/debian:sid` riscv64, image `sha256:c53e0503…` (2026-10-05), 313 packages, 2.0 GB |
| Python | 3.14.8 (Debian `python3.14` 3.14.8-1) |
| PyTorch | Debian `python3-torch` / `libtorch2.12` / `libtorch-dev` **2.12.1+dfsg-2** (`torch.__version__` = `2.12.1+debian`), reference BLAS (`libblas3` 3.12.1) |
| transformers | Debian `python3-transformers` 5.12.1-2; also pip `transformers==5.19.0` + `huggingface_hub==2.2.0` (+ `httpx2`, `httpcore2`, `truststore`, `click`, `regex`, `--no-deps`) in a side directory `build/qemu/py-tf519` on `PYTHONPATH` |
| tokenizers / safetensors | Debian 0.23.1 / 0.8.0 |
| compiler (in rootfs) | Debian `g++` 16.1 / `gcc-16` 16.2.0-3, glibc 2.43 |
| host reference | `sw/torch_npu/reports/e2e_Qwen3.5-0.8B.json`: macOS arm64, torch 2.14.1, transformers 5.19.0, host emulation |

PyTorch availability: Debian sid ships riscv64 builds of `python3-torch` 2.12.1,
`python3-transformers`, `python3-tokenizers` and `python3-safetensors`, so no
PyTorch cross-build was needed.  `torch_npu` compiles unchanged against the 2.12
headers (it was developed against 2.14; a header-only check against the
x86-64 2.12.1 wheel was done first).

## What was run, and timings

| step | command | wall time |
|---|---|---|
| static QEMU + libxnpu | `sw/qemu/build_static.sh` (64 jobs) | a few minutes (plus ~1 min for the container image the first time) |
| rootfs | `sw/qemu/mkrootfs.sh` (proot + patched qemu, ~250 packages) | 13 min 50 s (final script, fresh run, 24 cores; the rootfs used for the tests was made by an earlier revision plus the manual fixes that are now in the script) |
| libnpu + test_libnpu | `build_torch_npu.sh` (native g++ in emulation) | 120 s |
| torch_npu `_C` (7 TUs, 28.9 MB .so) | `build_torch_npu.sh` (`setup.py build_ext`, ninja, 32 jobs, emulated g++) | 1415 s |
| `import torch, torch_npu` | `sw/qemu/rv python3 ...` | 28-60 s (load-dependent) |
| unit tests | `sw/qemu/run_tests.sh` | see below |

### 1. Smoke test and `test_libnpu`

```
=== 1. xnpu_smoke
[xnpu] access fault at guest VA 0x7f04696a3000 (npu.exec of 1 descriptors at 0x5555555580c0)
xnpu_smoke: OK (descs=7 fmacs=12 bytes_rd=176 fault status=0x8000)
--- exit 0, 0.040 s
with QEMU_XNPU=0: exit 132 (132 = SIGILL expected)
=== 2. test_libnpu
libnpu: all tests passed
--- exit 0, 0.065 s
with QEMU_XNPU=0: exit 132 (132 = SIGILL expected)
```

`xnpu_smoke` (`tests/xnpu_smoke.c`) issues every instruction through
`npu_rocc.h`: SETR/GETR, a descriptor stream (SETR, ADDR, STORER, LOADR, COPY2D)
checked in memory, a FP32 GEMM, CFG perf-reset, PERF counters, STATUS, and a
STORER to a `PROT_READ` page, which is reported by `npu.fence` as `0x8000`
(and leaves the page unchanged).  `test_libnpu` was also cross-compiled with the
bootlin riscv64 gcc 13.3 (`make -C sw/libnpu CROSS=riscv64-linux- LDFLAGS=-static
RUN=.../qemu-riscv64 test`): pass.

### 2. torch_npu tests (`sw/torch_npu/tests`)

```
=== 3a. pytest test_kernels.py + tiny LLM
FAILED tests/test_kernels.py::test_div_and_alpha[dt2] - AssertionError: Tensor-likes are not close!
1 failed, 131 passed, 1 deselected in 81.01s (0:01:21)
=== 3b. pytest test_coverage_e2e.py::test_opinfo_subset (proot)
1 passed in 168.95s (0:02:48)
=== 3c. bitexact (riscv64 Xnpu vs host-emulation digests)
bitexact: 27/27 identical to host emulation
```

* Deselected: `test_descriptor_trace` (per-descriptor trace = host-emulation-only
  hook, `torch_npu.trace`; on riscv64 the statistics come from the perf counters).
* `test_div_and_alpha[float16]`: 2/561 elements differ by 1 fp16 ulp in
  `torch.sub(a, b, alpha=3)`.  The riscv64 CPU kernel (Debian build, no SIMD
  path) rounds `alpha*b` to fp16 before subtracting; the x86/ARM vectorized
  kernels and the NPU compute in fp32 and round once.  Scanning 40 seeds, the NPU
  is always within 0.5 ulp of the float64 result and the riscv CPU up to ~1 ulp,
  e.g. `a=-0.447265625, b=1.365234375`: exact `-4.542969`, NPU `-4.54296875`,
  riscv CPU `-4.5390625` (= `fp16(a - fp16(3*b))`).  Not an NPU/emulation issue.
* Found and fixed on the way: `test_matmul_k0_and_big_n` first failed with
  `descriptor error status 32768` — a K=0 GEMM passes a null row pointer with
  length 0; the glue's MMU check now ignores zero-length accesses (host emulation
  never dereferences them either).
* `test_tiny_llm_generate_npu_matches_cpu` (Debian transformers 5.12.1) passes: a
  random tiny Qwen3 generates identical tokens on `npu` and on the riscv64 CPU,
  and its W4A8 path runs.
* Full log: [`run_tests.log`](run_tests.log) (`taskset -c 0-23 sw/qemu/run_tests.sh`,
  `OMP_NUM_THREADS=8 XNPU_THREADS=12 OMP_WAIT_POLICY=PASSIVE`; an earlier run with
  16/32 spinning threads took 137 s for 3a instead of 81 s).

### 3. Cross-platform bit-exactness (`tests/bitexact.py`)

Deterministic inputs (integer-derived, `(k/256)/3`, no RNG or libm), 27 cases,
SHA-256 of each output: [`bitexact_host_arm64.json`](bitexact_host_arm64.json)
(macOS arm64, torch 2.14.1, functional model in-process) vs
[`bitexact_riscv64.json`](bitexact_riscv64.json) (riscv64, torch 2.12.1, real
Xnpu instructions): **27/27 identical digests and descriptor counts**, no CPU
fallback in any case.  One process: 2,754 Xnpu instructions (153 exec, 153
fence, 2,448 perf), 171 descriptors (13 GEMM, 61 VEC, 2 GATHER, 95 COPY2D).

### 4. End-to-end: Qwen3.5-0.8B on `npu` (`tests/e2e_riscv.py`)

Prompt `The RISC-V instruction set architecture was designed at UC Berkeley
because`, 32 greedy tokens, `attn_implementation="sdpa"`, model from the HF cache.
Reference token lists: `sw/torch_npu/reports/e2e_Qwen3.5-0.8B.json` (host).
`OMP_NUM_THREADS` = guest PyTorch CPU threads, `XNPU_THREADS` = NPU-model threads
(values per row below the table).

| transformers | run on riscv64 `npu` | tokens = host npu run | tokens = host CPU run | generate (32 tok) | prefill (13 tok) | decode / step |
|---|---|---|---|---|---|---|
| **5.19.0** (= host) | bf16 | **32/32** | 4/32 (first divergence 4, as on the host) | 1476 s | 93 s | 44.4 s |
| **5.19.0** | fp32 | **32/32** | **32/32** | 2739 s | 321 s | 77.7 s |
| **5.19.0** | W4A8 (`quantize_model_`) | **32/32** | 32/32 vs the host's CPU reference of the W4A8 model | 886 s * | 35 s * | 27.3 s * |
| 5.12.1 (Debian) | bf16 | 4/32 (first divergence 4) | 4/32 | 1539 s | 158 s | 44.3 s |
| 5.12.1 (Debian) | W4A8 | **32/32** | 32/32 vs the host's CPU reference of the W4A8 model | 3515 s | 73 s | 110.8 s |

Generated text (5.19.0, bf16, identical to the host npu bf16 run):
`' it was the first architecture to be designed for the RISC-V family. The RISC-V architecture is a 32-bit instruction set, and it is'`;
fp32 (identical to host npu fp32 and host CPU fp32):
`' it was the first architecture to be designed by a team of researchers. The RISC-V architecture is a 32-bit instruction set architecture (ISA) that'`;
W4A8: `' of its ability to run on a single core.\nThe RISC-V instruction set architecture was designed at UC Berkeley because of its ability to run on a single'`.

Wall times are emulator times on a shared, oversubscribed server; they are not
performance estimates.  Rows without `*`: two e2e processes ran concurrently with
16 guest + 32 model threads each and spinning OpenMP waits.  `*`: alone, pinned to
24 cores (`taskset -c 0-23`), `OMP_NUM_THREADS=8 XNPU_THREADS=12
OMP_WAIT_POLICY=PASSIVE` — 4x faster than the same W4A8 generation under the
first setting (3515 s), i.e. the spinning workers dominated.  The Debian-5.12 fp32 run
was stopped before it finished to free the shared machine.  Raw results:
[`e2e_riscv_Qwen3.5-0.8B_transformers5.19.json`](e2e_riscv_Qwen3.5-0.8B_transformers5.19.json),
[`e2e_riscv_Qwen3.5-0.8B_transformers5.12.json`](e2e_riscv_Qwen3.5-0.8B_transformers5.12.json),
[`e2e_riscv_Qwen3.5-0.8B_transformers5.19_w4a8.json`](e2e_riscv_Qwen3.5-0.8B_transformers5.19_w4a8.json)
(per-step NPU counters, last-step per-op breakdown, perf-counter deltas).

**Per-step NPU work equals the host run.**  With transformers 5.19.0 every one
of the 32 bf16 generation steps on riscv64 reports exactly the host's numbers
(`torch_npu.stats()` from the Xnpu perf counters vs the host's functional-model
counters): descriptors, DMA bytes read/written, FP MACs, INT MACs, VXU lane-ops
and CPU-fallback calls.  E.g. prefill: 2,790 descriptors, 2,113,659,788 bytes
read, 8,086,380,544 FP MACs, 76 fallback calls; decode step 1: 2,016
descriptors, 1,760,636,348 bytes read, 752,238,592 FP MACs, 22 fallback calls
(18 `aten::convolution` of the Gated-DeltaNet short conv + 4 `aten::copy_`).
The same holds for all 32 W4A8 steps (prefill: 2,976 descriptors, 6,468,993,024
INT MACs; decode: 2,202 descriptors, 1,045,608,764 bytes read, 497,614,848 INT
MACs).  Over the whole bf16 generation the guest-visible perf counters advanced by
65,803 descriptors, 56.9 GB read, 31.4 G FP MACs, 17.7 G lane-ops; fp32: 53,565
descriptors, 105 GB read.

### 5. Xnpu instruction / descriptor counts (`XNPU_STATS`)

Counted by QEMU per process (independently of the guest-visible perf
counters, which torch_npu reads around every kernel):

| process | Xnpu instructions | exec | fence | perf | setr/getr/status/cfg | descriptors | GEMM / VEC / GATHER / COPY2D / other | faults | time in NPU model |
|---|---|---|---|---|---|---|---|---|---|
| `xnpu_smoke` | 18 | 3 | 4 | 6 | 5 | 7 | 1 / 0 / 0 / 1 / 5 | 1 (intended) | 0.00 s |
| `test_libnpu` | 24 | 4 | 4 | 16 | 0 | 4 | 1 / 2 / 0 / 1 / 0 | 0 | 0.00 s |
| pytest `test_kernels.py` + tiny LLM | 79,920 | 4,440 | 4,440 | 71,040 | 0 | 5,239 | 559 / 2,659 / 31 / 1,990 / 0 | 0 | 1.34 s |
| OpInfo subset worker | 19,866 | 1,101 | 1,101 | 17,664 | 0 | 1,170 | 25 / 270 / 12 / 863 / 0 | 0 | 0.02 s |
| `bitexact.py` | 2,754 | 153 | 153 | 2,448 | 0 | 171 | 13 / 61 / 2 / 95 / 0 | 0 | 0.04 s |
| e2e W4A8 process (load, quantize 186 Linear layers on the NPU, 32-token generation) | 1,165,948 | 64,774 | 64,774 | 1,036,400 | 0 | 73,194 | 6,476 / 60,550 / 32 / 6,136 / 0 | 0 | 78.3 s of 18.2 min |

(`reports/xnpu_stats_tests.jsonl`; "time in NPU model" = wall time inside
`npu.exec`.)

Per native op call, torch_npu issues one `npu.exec` (all descriptors of the op), one
`npu.fence` and 2 x 8 `npu.perf` reads (perf counters before/after, for
`torch_npu.stats()`), hence perf ≈ 16 x exec.

## Notes

* **rootfs without root**: the riscv64 `debian:sid` image is pulled and exported
  with rootless podman; `apt-get` then runs under proot (`-q qemu-riscv64`, fake
  root).  Needed: `APT::Sandbox::User "root"`, dpkg `force-unsafe-io`,
  py3compile diverted to a no-op during the install (byte-compiling all of
  PyTorch in emulated Python is the slowest part; Python writes `__pycache__` on
  first import instead), and no-op `systemd-sysusers`/`systemctl` wrappers in
  `/usr/local/sbin` with apt's `DPkg::Path` including it (systemd's tools fail under proot; `libibverbs1` pulls in
  systemd through `libtorch` -> `libgloo0`).  Absolute symlinks are rewritten as
  relative ones (`relink_rootfs.py`) so that `qemu-riscv64 -L rootfs` resolves
  e.g. `libblas.so.3 -> /etc/alternatives/...` inside the rootfs.
* **Why two transformers versions**: with Debian's 5.12.1 the Qwen3.5 modeling
  code differs from the host run's 5.19.0 (prefill: 27,286 vs 2,790 descriptors;
  decode: 2,032 vs 2,016 per step), so bf16 greedy decoding departs from the host
  at token 4 — the position where the host CPU's top-2 logit margin is one bf16 ulp
  (host report).  With 5.19.0 on the same riscv64 PyTorch 2.12 the NPU work of
  every step is identical to the host and so are all 32 tokens.  W4A8 matches with
  both versions.
* **Speed**: decode steps take 27-45 s on the loaded server, vs ~4 s in host
  emulation on an M-series Mac.  In the W4A8 process ~93% of the time is emulated CPU work (Python, PyTorch
  dispatch for ~3,900 op calls/step, the CPU-fallback convolutions); the NPU model
  itself (native, OpenMP) accounts for the rest (`exec_s`).
