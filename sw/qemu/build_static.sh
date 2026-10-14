#!/bin/bash
# Build a statically linked qemu-riscv64 (linux-user + Xnpu) inside a Debian
# trixie container (rootless podman or docker), then copy it to WORK/bin.
#
#   sw/qemu/build_static.sh [WORK]      (default WORK = <repo>/build/qemu)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${1:-$ROOT/build/qemu}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
ENGINE="${ENGINE:-$(command -v podman || command -v docker)}"
IMG=localhost/xnpu-qemu-build:trixie
"$ENGINE" image exists "$IMG" 2>/dev/null || "$ENGINE" build -t "$IMG" -f "$HERE/Containerfile" "$HERE"
"$ENGINE" run --rm -v "$ROOT:/repo:ro" -v "$WORK:/work" -e JOBS="${JOBS:-}" -e STATIC=1 \
  -e QEMU_VERSION="${QEMU_VERSION:-11.1.2}" "$IMG" /repo/sw/qemu/build_qemu.sh /work/static
mkdir -p "$WORK/bin"   # replace atomically: running emulations keep the old binary
cp "$WORK/static/bin/qemu-riscv64" "$WORK/bin/.qemu-riscv64.new" && mv -f "$WORK/bin/.qemu-riscv64.new" "$WORK/bin/qemu-riscv64"
file "$WORK/bin/qemu-riscv64"
"$WORK/bin/qemu-riscv64" --version | head -1
