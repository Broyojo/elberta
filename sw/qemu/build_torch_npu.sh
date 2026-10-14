#!/bin/bash
# Build libnpu (+ test_libnpu) and the torch_npu extension natively inside the
# riscv64 rootfs (Debian g++ and python3-torch, run under proot + the patched
# qemu-riscv64).  NPU_TARGET=riscv is auto-selected by setup.py on riscv64:
# no functional model, npu_rocc.h emits the custom-0 instructions inline.
#
#   sw/qemu/build_torch_npu.sh [WORK]     (default WORK = <repo>/build/qemu)
#
# The sources are copied to WORK/src (same relative layout as the repository)
# so that the riscv64 _C.*.so does not land in the synced source tree.
# Result: WORK/src/sw/torch_npu/torch_npu/_C.cpython-3XX-riscv64-linux-gnu.so,
#         WORK/src/sw/libnpu/build-riscv/test_libnpu
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${1:-$ROOT/build/qemu}"
WORK="$(cd "$WORK" && pwd)"
S="$WORK/src"
JOBS="${JOBS:-16}"
mkdir -p "$S/sw" "$S/npu"
rsync -a --delete --exclude build --exclude build-riscv --exclude '*.so' --exclude __pycache__ \
  --exclude reports "$ROOT/sw/torch_npu" "$ROOT/sw/libnpu" "$S/sw/"
rsync -a --delete --exclude build "$ROOT/npu/include" "$ROOT/npu/func" "$S/npu/"

export XNPU_WORK="$WORK"
t0=$(date +%s)
"$HERE/rv" --proot make -C "$S/sw/libnpu" -j"$JOBS" all build-riscv/test_libnpu
t1=$(date +%s)
"$HERE/rv" --proot sh -c "cd '$S/sw/torch_npu' && MAX_JOBS=$JOBS python3 setup.py build_ext --inplace"
t2=$(date +%s)
ls -la "$S"/sw/torch_npu/torch_npu/_C*.so
echo "libnpu: $((t1 - t0)) s, torch_npu: $((t2 - t1)) s (emulated native build)"
