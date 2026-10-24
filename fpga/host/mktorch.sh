#!/bin/bash
# PyTorch image for the FPGA SoC's pmem region (on eic, after sw/qemu/{mkrootfs,build_torch_npu}.sh): the Debian
# riscv64 tree (python3-torch) under deb/, with the riscv64 torch_npu build, the tests, and optionally Qwen3.5-0.8B
# + transformers 5.19 for end-to-end generation; run.sh (top level) chroots into deb/ and runs torch/run_tests.sh.
#   mktorch.sh <image> [e2e]        (TESTS=<script in fpga/host/torch> picks what run.sh runs; default run_tests.sh)
#   linux-torch.elf from sw/linux/build_fpga.sh NpuFpgaPerfConfig torch; vcu128.py boot ... --load <image>@0x180000000
set -euo pipefail
IMG=$1; E2E=${2:-}
REPO=$HOME/edge-llm-soc; QW=$REPO/build/qemu; H=$REPO/fpga/host/torch
D=$(mktemp -d -p $HOME/work); trap "rm -rf $D" EXIT
mkdir -p $D/deb
# the rootfs without docs/locales/apt caches/compilers (as the Spike initrd)
tar -C $QW/rootfs --exclude=./usr/share/doc --exclude=./usr/share/man --exclude=./usr/share/locale \
    --exclude=./var/cache --exclude=./var/lib/apt/lists --exclude=./usr/libexec --exclude=./usr/lib/gcc \
    --exclude=./usr/include --exclude=./usr/lib/git-core --exclude=./usr/lib/libtorch-test --exclude=./usr/share/perl \
    --exclude=./proc --exclude=./sys --exclude=./dev -cf - . | tar -C $D/deb -xf -
mkdir -p $D/deb/{proc,sys,dev,tmp,root,opt/tests}
cp -a $QW/src/sw/torch_npu $D/deb/opt/torch_npu
cp $REPO/sw/qemu/tests/bitexact.py $H/matmul.py $H/opdiff.py $H/readback.py $H/history.py $H/run_tests.sh $H/debug_tests.sh $D/deb/opt/tests/
if [ "$E2E" = e2e ]; then
  mkdir -p $D/deb/opt/model $D/deb/opt/ref
  cp -L $HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/* $D/deb/opt/model/
  cp -a $QW/py-tf519 $D/deb/opt/py-tf519
  cp $REPO/sw/qemu/tests/e2e_riscv.py $H/show_e2e.py $D/deb/opt/tests/
  cp $REPO/sw/torch_npu/reports/e2e_Qwen3.5-0.8B.json $D/deb/opt/ref/
fi
cat > $D/run.sh <<'SH'
#!/bin/sh
# chroot into the Debian tree on the DAX-mounted image (read-only; /tmp is a tmpfs)
R=/models/deb
mount -t proc proc $R/proc; mount -t sysfs sys $R/sys; mount -t devtmpfs dev $R/dev; mount -t tmpfs tmp $R/tmp
chroot $R /bin/sh /opt/tests/@TESTS@
SH
sed -i "s|@TESTS@|${TESTS:-run_tests.sh}|" $D/run.sh
chmod +x $D/run.sh
MB=$(( $(du -sm $D | cut -f1) * 11 / 10 + 128 ))
[ $MB -le 8192 ] || { echo "image $MB MB > 8 GB pmem region"; exit 1; }
rm -f $IMG
mke2fs -q -t ext4 -b 4096 -O ^has_journal -E stride=512,stripe_width=512,root_owner=0:0 -d $D $IMG ${MB}M
echo "$IMG: $MB MB"
