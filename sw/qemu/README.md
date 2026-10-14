# sw/qemu — RISC-V Linux + PyTorch on the Xnpu instructions (QEMU)

This directory makes the NPU software stack run **as riscv64 Linux code that
executes the real Xnpu custom instructions** (`npu/include/npu_isa.h`):

* `qemu-riscv64` (QEMU 11.1.2 linux-user) patched to decode **custom-0**
  (opcode `0001011`, RoCC R-type, `funct7` = EXEC/SETR/GETR/FENCE/STATUS/CFG/PERF,
  `funct3` = {xd, xs1, xs2}) and to execute it with the NPU functional model
  (`npu/func`, linked in as `libxnpu.a`) on the guest process' virtual memory;
* a Debian sid riscv64 userspace with Python 3.14, `python3-torch` 2.12.1 and
  `python3-transformers` 5.12.1 (prebuilt Debian packages; no cross-built PyTorch);
* `sw/libnpu` and the `torch_npu` extension built *natively* in that userspace
  (`NPU_TARGET=riscv`: no functional model in the binaries, `npu_rocc.h` inline asm).

Results (unit tests, torch_npu kernel tests, Qwen3.5-0.8B generation on device
`npu`, instruction counts and timings): [`reports/riscv_pytorch.md`](reports/riscv_pytorch.md).

```
 riscv64 process (Debian sid userspace, emulated by QEMU TCG)
   python3 / PyTorch 2.12 / transformers  ->  torch_npu (_C.so, riscv64)  ->  libnpu kernels
     -> npu_rocc.h:  .insn r CUSTOM_0, f3, f7, rd, rs1, rs2          (real Xnpu encodings)
 qemu-riscv64 + patches/qemu-11.1.2-xnpu.patch
   decode custom-0 (xnpu.decode) -> helper_xnpu(funct7, rs1, rs2) -> libxnpu.a
     xnpu/xnpu_glue.cc: per-process NPU (P regs, perf counters, sticky error)
       npu::Sim (npu/func) with a Mem that maps guest VA -> host pointer
       (linux-user maps the guest linearly at guest_base; ranges are checked
        against QEMU's page flags: unmapped / read-only -> NPU access fault)
```

## Files

| file | purpose |
|---|---|
| `patches/qemu-11.1.2-xnpu.patch` | QEMU patch: `target/riscv/xnpu.decode`, `tcg/insn_trans/trans_xnpu.c.inc`, `tcg/xnpu_helper.c`, helper/decoder-table/meson wiring, exit hook for statistics |
| `xnpu/xnpu_glue.cc`, `xnpu/xnpu.h`, `xnpu/Makefile` | `libxnpu.a` = functional model + instruction semantics + guest-memory `Mem` + statistics |
| `build_qemu.sh` | download QEMU, apply patch, build `libxnpu.a`, configure `riscv64-linux-user`, build |
| `build_static.sh`, `Containerfile` | run `build_qemu.sh` with `STATIC=1` in a Debian trixie container (rootless podman): a static `qemu-riscv64` that runs on any x86-64 Linux (needed on RHEL 8, whose glibc is too old for QEMU 11) |
| `mkrootfs.sh` | Debian sid riscv64 rootfs: export the `debian:sid` riscv64 image, `apt-get install` PyTorch & co. under proot + the patched QEMU (no root, no binfmt_misc) |
| `relink_rootfs.py` | rewrite absolute symlinks in the rootfs as relative ones (needed for `-L`) |
| `rv` | run a riscv64 program: `rv CMD` = `qemu-riscv64 -L rootfs`; `rv --proot CMD` = chroot-like (child processes, compilers, apt) |
| `build_torch_npu.sh` | native (emulated) build of `sw/libnpu` (+`test_libnpu`) and `sw/torch_npu` in the rootfs, in a copy of the sources under `WORK/src` |
| `run_tests.sh` | smoke test, `test_libnpu`, `test_kernels.py` + tiny LLM, OpInfo subset, bit-exactness vs host, optional e2e (`E2E=1`) |
| `tests/xnpu_smoke.c` | every Xnpu instruction via `npu_rocc.h`; descriptor execution, perf counters, access fault |
| `tests/bitexact.py` | SHA-256 of 27 native kernel outputs on deterministic inputs; host emulation and riscv64 must agree (`reports/bitexact_*.json`) |
| `tests/e2e_riscv.py` | Qwen3.5 greedy generation on `npu` (bf16, W4A8, fp32) compared with the host-emulation tokens of `sw/torch_npu/reports/e2e_<model>.json` |

## Reproduce

On the EIC server (RHEL 8, rootless podman); `WORK` defaults to `<repo>/build/qemu`:

```bash
sw/qemu/build_static.sh                    # ~3 min: build/qemu/bin/qemu-riscv64 (static)
sw/qemu/mkrootfs.sh                        # ~25 min: Debian sid riscv64 + python3-torch (emulated apt)
sw/qemu/build_torch_npu.sh                 # ~25 min: libnpu, test_libnpu, torch_npu _C (emulated native g++)
taskset -c 0-23 sw/qemu/run_tests.sh       # smoke, test_libnpu, pytest, bitexact (~6 min)
# Qwen3.5-0.8B on npu; the host reference run used transformers 5.19.0, Debian has 5.12.1:
sw/qemu/rv --proot python3 -m pip install --no-deps --no-compile --target $PWD/build/qemu/py-tf519 \
    transformers==5.19.0 huggingface_hub==2.2.0 httpx2==2.13.1 httpcore2==2.13.1 truststore click==8.5.0 regex==2026.9.29
PYTHONPATH=$PWD/build/qemu/py-tf519 E2E=1 E2E_ARGS="--runs bf16,fp32,w4a8 --out build/qemu/e2e.json" \
    taskset -c 0-23 sw/qemu/run_tests.sh   # ~25-60 min per run on the shared server
```

Individual commands:

```bash
PYTHONPATH=build/qemu/src/sw/torch_npu sw/qemu/rv python3 -c 'import torch, torch_npu; print(torch.ones(3, device="npu") * 2)'
XNPU_STATS=1 sw/qemu/rv build/qemu/src/sw/libnpu/build-riscv/test_libnpu   # prints Xnpu instruction/descriptor counts at exit
QEMU_XNPU=0 sw/qemu/rv build/qemu/tests/xnpu_smoke                        # instructions disabled -> SIGILL (exit 132)
# cross-compiled alternative (bootlin/Debian cross gcc, static):
make -C sw/libnpu CROSS=riscv64-linux- LDFLAGS=-static RUN=$PWD/build/qemu/bin/qemu-riscv64 test
```

A dynamically linked QEMU can be built without the container where the host
glibc is >= 2.32: `sw/qemu/build_qemu.sh` (needs glib >= 2.66, ninja, python3, a
C++17/OpenMP compiler).

### Runtime knobs (environment of `qemu-riscv64`)

| variable | effect |
|---|---|
| `QEMU_XNPU=0` | do not decode custom-0 (Xnpu instructions raise SIGILL) |
| `XNPU_THREADS=n` | OpenMP threads of the functional model (default: all host cores; `run_tests.sh` uses 12) |
| `OMP_NUM_THREADS`, `OMP_WAIT_POLICY` | shared by the guest's and QEMU's libgomp (same process environment); `PASSIVE` avoids spinning workers, which matters a lot under emulation |
| `XNPU_STATS=1` / `stderr` / `<file>` | at process exit: Xnpu instructions per funct7, descriptors per opcode, bytes, MACs, time in the NPU model (stderr, or one JSON line appended to the file) |
| `XNPU_TRACE=1` | one stderr line per `npu.exec` |

## Semantics and design notes

* **Encoding** — exactly `sw/libnpu/npu_rocc.h`: custom-0, `funct7` selects the
  operation, `funct3` bits {xd, xs1, xs2} say which registers are read/written.
  `funct7 >= 7` is an illegal instruction.  The decoder is last in QEMU's RISC-V
  decoder table, so vendor extensions that also use custom-0 (XThead, MIPS) keep
  precedence on those CPU models.
* **Instruction semantics** — identical to the host-emulation backend
  (`sw/libnpu/npu_host.cc`): `npu.exec` runs the descriptor stream to completion
  inside the instruction (the hardware is asynchronous; since every observation
  goes through `npu.getr`/`npu.fence`, which wait for earlier work, this is
  indistinguishable for software); `npu.fence` returns and clears the sticky error;
  `npu.status` never reports busy; `npu.cfg` key 1 resets the perf counters;
  `npu.perf` reads `NPU_PERF_*` (the functional model does not model cycles or the
  TLB: `CYCLES_BUSY`/`TLB_MISSES` read 0).
* **Memory** — descriptors and all operand pointers are guest virtual addresses
  (unified memory: a `tensor.data_ptr()` is a valid NPU operand).  The glue's
  `npu::Mem` checks each accessed range (page-rounded, cached per host thread and
  invalidated at every `npu.exec`) with QEMU's `page_check_range` and returns
  `g2h(va)`.  An access to an unmapped page, or a write to a read-only page,
  reads zeros / drops the write and sets error bit `0x8000` (reported by
  `npu.fence`; QEMU-specific, the ISA does not define fault codes yet).
* **Per process** — one NPU state per QEMU process = per emulated Linux process
  (state is inherited across `fork`, like everything in linux-user).  Guest threads
  are serialised on a mutex around each instruction.
* **Host threads** — the functional model uses OpenMP worker threads in the QEMU
  process; asynchronous signals are blocked while it runs so that QEMU's guest
  signal handling never sees a thread it does not know.
* **Statistics** — QEMU's `preexit_cleanup` (exit/exit_group) calls into the glue
  so that `XNPU_STATS` reports are written even though linux-user exits with the
  raw `exit_group` syscall.

## Limitations

* linux-user only.  `qemu-system-riscv64` would need the NPU's own address
  translation (walk the hart's `satp` page tables for each descriptor access, as
  the RTL's TLB does) and physical-memory access; the decoder returns "illegal" in
  system mode.
* `npu.exec` is synchronous; there is no model of NPU timing, queue depth or
  overlap with the CPU.  Wall times are those of the emulator, not of the SoC.
* Everything on the CPU side (Python, PyTorch dispatch, CPU-fallback kernels) is
  TCG-emulated rv64gc code (Debian's baseline; no RVV), ~10-50x slower than native.
* RISC-V pointer masking (tagged pointers) in descriptors is not handled.
