#!/bin/bash
# Build qemu-riscv64 (linux-user) with the Xnpu custom instructions.
#
#   sw/qemu/build_qemu.sh [WORK]        (default WORK = <repo>/build/qemu)
#
# 1. downloads QEMU $QEMU_VERSION and applies patches/qemu-$QEMU_VERSION-xnpu.patch
# 2. builds libxnpu.a (npu/func functional model + xnpu/xnpu_glue.cc) and copies
#    it to target/riscv/xnpu/ in the QEMU tree
# 3. configures riscv64-linux-user only and builds; result: WORK/bin/qemu-riscv64
#
# Needs: a C/C++ compiler with OpenMP, python3 (>= 3.9), ninja, glib-2.0 >= 2.66
# (pkg-config), curl, patch, and glibc >= 2.32 headers (QEMU 11 uses MADV_COLD
# etc.; RHEL 8 is too old -> use build_static.sh, which runs this script with
# STATIC=1 in a Debian trixie container).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
QEMU_VERSION="${QEMU_VERSION:-11.1.2}"
WORK="${1:-$ROOT/build/qemu}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
SRC="$WORK/qemu-$QEMU_VERSION"

cd "$WORK"
[ -f "qemu-$QEMU_VERSION.tar.xz" ] || curl -fsSLO "https://download.qemu.org/qemu-$QEMU_VERSION.tar.xz"
if [ ! -f "$SRC/.xnpu-patched" ]; then
  rm -rf "$SRC"
  tar --no-same-owner -xf "qemu-$QEMU_VERSION.tar.xz"
  (cd "$SRC" && patch -p1 < "$HERE/patches/qemu-$QEMU_VERSION-xnpu.patch")
  touch "$SRC/.xnpu-patched"
fi

# NPU functional model + glue (host code, C++17/OpenMP)
make -C "$HERE/xnpu" BUILD="$WORK/xnpu-build" CXX="${CXX:-g++}" -j"$JOBS"
mkdir -p "$SRC/target/riscv/xnpu"
cp "$WORK/xnpu-build/libxnpu.a" "$SRC/target/riscv/xnpu/libxnpu.a"

LDX="" STATICOPT=""
if [ "${STATIC:-0}" = 1 ]; then
  STATICOPT=--static   # self-contained binary (also links libstdc++/libgomp statically)
elif [ -n "${CONDA_PREFIX:-}" ]; then
  LDX="-Wl,-rpath,$CONDA_PREFIX/lib"   # conda glib/libstdc++/libgomp
fi
if [ ! -f "$SRC/build/build.ninja" ]; then
  (cd "$SRC" && ./configure --target-list=riscv64-linux-user --disable-docs --disable-werror --disable-libdw \
     --cc="${CC:-gcc}" --cxx="${CXX:-g++}" $STATICOPT \
     --prefix="$WORK/install" ${LDX:+--extra-ldflags="$LDX"})
fi
rm -f "$SRC/build/qemu-riscv64"   # relink against the fresh libxnpu.a
ninja -C "$SRC/build" -j"$JOBS" qemu-riscv64
mkdir -p "$WORK/bin"
cp "$SRC/build/qemu-riscv64" "$WORK/bin/.qemu-riscv64.new" && mv -f "$WORK/bin/.qemu-riscv64.new" "$WORK/bin/qemu-riscv64"
"$WORK/bin/qemu-riscv64" --version | head -1
echo "built $WORK/bin/qemu-riscv64"
