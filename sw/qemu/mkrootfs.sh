#!/bin/bash
# Create a Debian sid riscv64 root filesystem with Python 3, PyTorch
# (python3-torch), transformers and a native toolchain, without root:
#   1. export the riscv64 debian:sid container image (rootless podman/docker pull only)
#   2. apt-get install inside it under proot (fake root, chroot-like path
#      translation) + the patched qemu-riscv64 (no binfmt_misc needed)
#
#   sw/qemu/mkrootfs.sh [WORK]          (default WORK = <repo>/build/qemu)
# Result: WORK/rootfs, WORK/rootfs-packages.txt.  Needs WORK/bin/qemu-riscv64
# (build_static.sh) and WORK/tools/proot (downloaded if missing).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${1:-$ROOT/build/qemu}"
WORK="$(cd "$WORK" && pwd)"
RFS="$WORK/rootfs"
ENGINE="${ENGINE:-$(command -v podman || command -v docker)}"
IMAGE="${IMAGE:-docker.io/library/debian:sid}"
PKGS="${PKGS:-python3 python3-torch python3-transformers python3-pytest python3-dev python3-setuptools \
  g++ make ninja-build file ca-certificates}"

mkdir -p "$WORK/tools"
if [ ! -x "$WORK/tools/proot" ]; then
  curl -fsSL -o "$WORK/tools/proot" https://github.com/proot-me/proot/releases/download/v5.5.0/proot
  chmod +x "$WORK/tools/proot"
fi

if [ ! -d "$RFS/usr" ]; then
  "$ENGINE" pull --arch riscv64 "$IMAGE"
  "$ENGINE" image inspect "$IMAGE" --format '{{.Id}} {{.Architecture}} {{.Created}}' > "$WORK/rootfs-image.txt"
  cid=$("$ENGINE" create --arch riscv64 "$IMAGE" /bin/true)
  mkdir -p "$RFS"
  "$ENGINE" export "$cid" | tar -x --no-same-owner -C "$RFS" --exclude='dev/*'
  "$ENGINE" rm "$cid" >/dev/null
  # rootless: apt cannot drop privileges to _apt; keep the image small
  echo 'APT::Sandbox::User "root";' > "$RFS/etc/apt/apt.conf.d/99nosandbox"
  printf 'path-exclude=/usr/share/doc/*\npath-exclude=/usr/share/man/*\npath-exclude=/usr/share/locale/*\n' \
    > "$RFS/etc/dpkg/dpkg.cfg.d/99nodoc"
  echo force-unsafe-io > "$RFS/etc/dpkg/dpkg.cfg.d/99unsafeio"   # no fsync per file (slow under proot)
fi

# Byte-compiling every installed .py file in emulated Python dominates the
# install time: divert py3compile to a no-op while installing (Python writes
# __pycache__ on first import instead), then restore it.
"$HERE/rv" --proot sh -c 'dpkg-divert --local --rename --divert /usr/bin/py3compile.real --add /usr/bin/py3compile &&
  printf "#!/bin/sh\nexit 0\n" > /usr/bin/py3compile && chmod +x /usr/bin/py3compile'
"$HERE/rv" --proot sh -c "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $PKGS"
"$HERE/rv" --proot sh -c 'rm -f /usr/bin/py3compile && dpkg-divert --local --rename --remove /usr/bin/py3compile'
"$HERE/rv" --proot dpkg-query -W -f '${Package} ${Version}\n' > "$WORK/rootfs-packages.txt"
grep -E '^(python3|python3.[0-9]+|python3-torch|libtorch[0-9.]+|python3-transformers|python3-tokenizers|python3-safetensors|python3-numpy|g\+\+|gcc-[0-9]+|libc6) ' \
  "$WORK/rootfs-packages.txt" || true
