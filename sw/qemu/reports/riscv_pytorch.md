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
  the host.  W4A8: 32/32 identical.  fp32: see the table.
* About 66k-97k NPU descriptors per 32-token generation were executed through
  roughly 2-4 million Xnpu instructions per process (counts below).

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
| static QEMU + libxnpu | `sw/qemu/build_static.sh` (64 jobs) | a few minutes (container image build ~1 min the first time) |
| rootfs | `sw/qemu/mkrootfs.sh` (proot + patched qemu, 235 packages, 323 MB of .debs) | ~20 min apt + ~3 min `libtorch-dev pybind11-dev` (see "rootfs notes") |
| libnpu + test_libnpu | `build_torch_npu.sh` (native g++ in emulation) | 120 s |
| torch_npu `_C` (7 TUs, 28.9 MB .so) | `build_torch_npu.sh` (`setup.py build_ext`, ninja, 32 jobs, emulated g++) | 1415 s |
| `import torch, torch_npu` | `sw/qemu/rv python3 ...` | 55-60 s |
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
1 failed, 131 passed, 1 deselected in 137.46s (0:02:17)
=== 3b. pytest test_coverage_e2e.py::test_opinfo_subset (proot)
1 passed in 212.81s (0:03:32)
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
* Earlier (Debian transformers 5.12 is not involved in these tests) the
  `test_tiny_llm_generate_npu_matches_cpu` test passes: a random tiny Qwen3
  generates identical tokens on `npu` and on the riscv64 CPU, and its W4A8 path runs.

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
`OMP_NUM_THREADS=16` (guest PyTorch CPU threads), `XNPU_THREADS=32` (NPU model).

E2E_TABLE

PER_STEP

### 5. Xnpu instruction / descriptor counts (`XNPU_STATS`)

Counted by QEMU per process (independently of the guest-visible perf
counters, which torch_npu reads around every kernel):

XNPU_TABLE

Per native op, torch_npu issues one `npu.exec` (all descriptors of the op), one
`npu.fence` and 2 x 8 `npu.perf` reads (perf counters before/after, for
`torch_npu.stats()`), hence perf ≈ 16 x exec.

## Notes

* **rootfs without root**: the riscv64 `debian:sid` image is pulled and exported
  with rootless podman; `apt-get` then runs under proot (`-q qemu-riscv64`, fake
  root).  Needed: `APT::Sandbox::User "root"`, dpkg `force-unsafe-io`,
  py3compile diverted to a no-op during the install (byte-compiling all of
  PyTorch in emulated Python is the slowest part; Python writes `__pycache__` on
  first import instead), and no-op `systemd-sysusers`/`systemctl` wrappers in
  `/usr/local/sbin` (systemd's tools fail under proot; `libibverbs1` pulls in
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
* **Speed**: decode steps take ~45 s (bf16) on the loaded server, vs ~4 s in host
  emulation on an M-series Mac.  Most of it is emulated CPU work (Python, PyTorch
  dispatch for ~3,900 op calls/step, CPU-fallback convolutions); see `exec_s` in
  the instruction table for the time spent inside the NPU model.
