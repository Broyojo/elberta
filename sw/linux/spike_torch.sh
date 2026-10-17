#!/bin/bash
# PyTorch on the full SoC software stack: OpenSBI + our Linux 6.12 kernel on Spike with the Xnpu
# extension behind the hart MMU, a Debian riscv64 userspace (python3-torch) as the initrd, and the
# riscv64 torch_npu build. Runs sw/qemu/tests/bitexact.py (27 native NPU kernels) and a matmul check,
# then powers off.  Runs on eic after sw/qemu/{build_static,mkrootfs,build_torch_npu}.sh.
#
#   sw/linux/spike_torch.sh [build|run|all]     (default all; log in ~/work/runs/spike_torch<SUFFIX>.log)
#   TESTS=e2e: instead, greedy Qwen3.5-0.8B generation on device npu (W4A8, E2E_TOKENS tokens) compared with
#   the host-emulation tokens (sw/torch_npu/reports/e2e_Qwen3.5-0.8B.json); model, tokenizer and
#   transformers 5.19 go into the initrd
set -euo pipefail
REPO=$HOME/edge-llm-soc
W=$HOME/work/linux
QW=$REPO/build/qemu                 # rootfs + riscv64 torch_npu build (sw/qemu)
OUT=$W/out-spike-torch
SPIKE=$HOME/work/chipyard/.conda-env/riscv-tools/bin/spike
MEM=${SPIKE_MEM:-16384}
step=${1:-all}
TESTS=${TESTS:-basic}
SUF=$([ $TESTS = basic ] || echo _$TESTS)
KOUT=$OUT                           # kernel (shared by the test sets)
OUT=$OUT$SUF
E2E_TOKENS=${E2E_TOKENS:-8}

build() {
  # kernel: the usual config plus what CPython/PyTorch expect from a general-purpose kernel; no built-in
  # initramfs (the Debian tree comes in as the initrd)
  KX='CONFIG_INITRAMFS_SOURCE=""
CONFIG_SYSVIPC=y
CONFIG_POSIX_MQUEUE=y
CONFIG_FILE_LOCKING=y
CONFIG_ADVISE_SYSCALLS=y
CONFIG_MEMBARRIER=y
CONFIG_RSEQ=y
CONFIG_KCMP=y
CONFIG_FHANDLE=y
CONFIG_PROC_SYSCTL=y
CONFIG_NET=y
CONFIG_UNIX=y
CONFIG_INET=y
CONFIG_MAGIC_SYSRQ=y'
  cd $REPO && OUTSUFFIX=-torch KCONFIG_EXTRA="$KX" bash sw/linux/build.sh spike | tail -1
  # initrd: the Debian rootfs without docs/locales/apt caches, plus torch_npu, the tests and /init
  mkdir -p $OUT; S=$OUT/stage; rm -rf $S; mkdir -p $S/opt/tests $S/proc $S/sys $S/dev $S/tmp $S/root
  cp -a $QW/src/sw/torch_npu $S/opt/torch_npu
  cp $REPO/sw/qemu/tests/bitexact.py $S/opt/tests/
  cat > $S/opt/tests/matmul.py <<'PY'
import time, torch, torch_npu
a = torch.randn(128, 256); b = torch.randn(256, 96)
t = time.time(); c = (a.to("npu") @ b.to("npu")).cpu(); dt = time.time() - t
err = (c - a @ b).abs().max().item()
print(f"npu matmul 128x256x96: max|err| vs CPU = {err:.2e}  ({dt:.2f} s wall in Spike)", "PASS" if err < 1e-3 else "FAIL")
print("stats:", {k: v for k, v in torch_npu.stats().items() if k == "_total"})
PY
  if [ $TESTS = e2e ]; then
    mkdir -p $S/opt/model $S/opt/ref
    cp -L $HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/* $S/opt/model/
    cp -a $QW/py-tf519 $S/opt/py-tf519
    cp $REPO/sw/qemu/tests/e2e_riscv.py $S/opt/tests/
    cp $REPO/sw/torch_npu/reports/e2e_Qwen3.5-0.8B.json $S/opt/ref/
    cat > $S/opt/tests/show_e2e.py <<'PY'
import json
r = json.load(open("/tmp/e2e.json"))
r["runs"] = {l: {k: v for k, v in rr.items() if k != "steps"} for l, rr in r["runs"].items()}
print(json.dumps(r))
PY
    TESTCMD="python3 /opt/tests/e2e_riscv.py --model /opt/model --runs w4a8 --tokens $E2E_TOKENS --ref /opt/ref/e2e_Qwen3.5-0.8B.json --out /tmp/e2e.json; echo '=== e2e json'; python3 /opt/tests/show_e2e.py"
  else
    TESTCMD="echo '=== matmul'; python3 /opt/tests/matmul.py; echo '=== bitexact'; python3 /opt/tests/bitexact.py"
  fi
  cat > $S/init <<'SH'
#!/bin/sh
mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev; mount -t tmpfs tmp /tmp
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8
export TORCH_NPU_DIR=/opt/torch_npu PYTHONPATH=/opt/torch_npu PYTHONDONTWRITEBYTECODE=1
echo "=== $(uname -a)"; grep -c ^processor /proc/cpuinfo; head -3 /proc/meminfo
echo "=== import torch, torch_npu"
python3 -c 'import time; t=time.time(); import torch, torch_npu; print("torch", torch.__version__, "torch_npu ok", round(time.time()-t,1), "s")'
@TESTCMD@
echo "=== torch done"
echo o > /proc/sysrq-trigger; sleep 60
SH
  python3 - $S/init "$TESTCMD" <<'PY'
import sys; p, cmd = sys.argv[1], sys.argv[2]; s = open(p).read(); open(p, "w").write(s.replace("@TESTCMD@", cmd))
PY
  [ $TESTS = e2e ] && sed -i 's|^export TORCH_NPU_DIR=.*|export TORCH_NPU_DIR=/opt/torch_npu PYTHONPATH=/opt/py-tf519:/opt/torch_npu PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1|' $S/init
  chmod +x $S/init
  cd $QW/rootfs
  { find . -path ./usr/share/doc -prune -o -path ./usr/share/man -prune -o -path ./usr/share/locale -prune \
         -o -path ./var/cache -prune -o -path ./var/lib/apt/lists -prune -o -path ./proc -prune -o -path ./sys -prune \
         -o -path ./dev -prune -o -path ./usr/libexec -prune -o -path ./usr/lib/gcc -prune -o -path ./usr/include -prune \
         -o -path ./usr/lib/git-core -prune -o -path ./usr/lib/libtorch-test -prune -o -path ./usr/share/perl -prune \
         -o -print; } | cpio -o -H newc -R 0:0 --quiet > $OUT/initrd.cpio
  cd $S && find . | cpio -o -H newc -R 0:0 --quiet -A -F $OUT/initrd.cpio
  ls -la $OUT/initrd.cpio $KOUT/fw_payload.elf
}

run() {
  cd $HOME/work/runs
  SP="$SPIKE -m$MEM --extlib=$REPO/sw/spike/build/libxnpu.so --extension=xnpu --initrd=$OUT/initrd.cpio"
  # Spike writes linux,initrd-start/end as single 32-bit cells, which truncates an initrd placed above
  # 4 GB; re-emit them as 64-bit values (Linux reads either length) and pass the fixed tree with --dtb
  $SP --dump-dts $KOUT/fw_payload.elf > $OUT/spike.dts
  python3 - $OUT/spike.dts $OUT/initrd.cpio $MEM <<'PY'
import os, re, sys
dts, initrd, mem = sys.argv[1], sys.argv[2], int(sys.argv[3])
size = os.path.getsize(initrd); end = 0x80000000 + (mem << 20)
s = open(dts).read()
lo = int(re.search(r"linux,initrd-start = <(0x[0-9a-f]+|\d+)>", s).group(1), 0)
start = ((end - size) & ~0xffffffff) | lo
if start > end - size: start -= 1 << 32
s = re.sub(r"linux,initrd-start = <[^>]*>", f"linux,initrd-start = <0x{start >> 32:x} 0x{start & 0xffffffff:x}>", s)
s = re.sub(r"linux,initrd-end = <[^>]*>", f"linux,initrd-end = <0x{(start + size) >> 32:x} 0x{(start + size) & 0xffffffff:x}>", s)
# a bootloader-provided seed initialises the kernel CRNG at boot: Spike's instruction-driven timer gives
# the jitter-entropy fallback nothing to work with, so getrandom() (os.urandom in CPython) would block forever
seed = " ".join(f"0x{int.from_bytes(os.urandom(4), 'little'):08x}" for _ in range(16))
s = re.sub(r"(chosen \{)", r"\1\n    rng-seed = <" + seed + ">;", s, count=1)
open(dts, "w").write(s); print(f"initrd at 0x{start:x}..0x{start + size:x}")
PY
  dtc -I dts -O dtb -o $OUT/spike.dtb $OUT/spike.dts 2>/dev/null || $HOME/work/chipyard/.conda-env/bin/dtc -I dts -O dtb -o $OUT/spike.dtb $OUT/spike.dts
  $SP --dtb=$OUT/spike.dtb $KOUT/fw_payload.elf > spike_torch$SUF.log 2>&1 || true
  grep -aE "^=== |PASS|FAIL|torch |Error|Traceback" spike_torch$SUF.log | head -60
}

case $step in build) build ;; run) run ;; all) build; run ;; esac
