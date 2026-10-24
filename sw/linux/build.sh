#!/bin/bash
# Build Linux + BusyBox initramfs + OpenSBI fw_payload for the edge-LLM SoC.
#   build.sh <chipyard-config-name> [extra files to put in /bin of the initramfs...]
# Runs on eic. Sources in ~/work/linux (kernel 6.12.48, busybox 1.36.1, opensbi v1.6).
set -e
CONFIG=${1:-NpuRocketConfig}; shift || true
W=$HOME/work/linux
TC=$HOME/opt/riscv64-lp64d--glibc--stable-2024.05-1/bin
export PATH=$TC:$PATH
CROSS=riscv64-buildroot-linux-gnu-
command -v ${CROSS}gcc >/dev/null || CROSS=riscv64-linux-
REPO=$HOME/edge-llm-soc
OUT=$W/out-$CONFIG${OUTSUFFIX}
mkdir -p $OUT
J=64

# ---- busybox (static)
if [ ! -x $W/busybox-1.36.1/busybox ]; then
  cd $W/busybox-1.36.1
  make CROSS_COMPILE=$CROSS defconfig >/dev/null
  sed -i 's/# CONFIG_STATIC is not set/CONFIG_STATIC=y/; s/CONFIG_TC=y/# CONFIG_TC is not set/' .config
  make CROSS_COMPILE=$CROSS -j$J >/dev/null 2>&1 || make CROSS_COMPILE=$CROSS -j$J
fi

# ---- rootfs
R=$OUT/rootfs
rm -rf $R && mkdir -p $R/{bin,sbin,etc,proc,sys,dev,tmp,root}
cp $W/busybox-1.36.1/busybox $R/bin/
for a in sh ls cat echo head tail grep wc mount dmesg uname free top ps sleep poweroff date time df mkdir cut chroot; do ln -sf busybox $R/bin/$a; done
for f in "$@"; do cp $f $R/bin/; done
cat > $R/init <<'INIT'
#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev 2>/dev/null
echo "=== edge-llm-soc Linux up: $(uname -a)"
cat /proc/cpuinfo | head -12
free
for t in /bin/npu_*; do [ -x "$t" ] && { echo "=== running $t"; $t; echo "=== $t exit $?"; }; done
# FPGA: a pmem region (device tree) holding an ext4 image written by the host -> /models, mapped with DAX;
# its run.sh, if any, runs next
# (the NVDIMM bus probes asynchronously; the struct pages of a large region take a while on a slow core)
if [ -d /sys/bus/nd/devices/region0 ]; then
  n=0; while [ ! -b /dev/pmem0 ] && [ $n -lt 600 ]; do sleep 1; n=$((n + 1)); done
  echo "pmem0 after $n s (uptime $(cut -d' ' -f1 /proc/uptime) s)"
fi
if [ -b /dev/pmem0 ]; then
  mkdir -p /models
  mount -t ext4 -o dax,ro /dev/pmem0 /models 2>/dev/null || mount -t ext4 -o ro /dev/pmem0 /models
  grep pmem0 /proc/mounts
  [ -x /models/run.sh ] && { echo "=== running /models/run.sh"; cd /models; ./run.sh; echo "=== /models/run.sh exit $?"; cd /; }
fi
echo "=== init done"
poweroff -f
INIT
# INIT_SHELL=1: an interactive shell on the console instead of powering off (FPGA)
[ -n "$INIT_SHELL" ] && sed -i 's|^poweroff -f$|exec /bin/sh </dev/console >/dev/console 2>\&1|' $R/init
chmod +x $R/init
cat > $OUT/initramfs.list <<LIST
dir /dev 0755 0 0
nod /dev/console 0600 0 0 c 5 1
LIST

# ---- kernel
K=$W/linux-6.12.48
python3 $REPO/sw/linux/apply_xnpu.py $K
cd $K
make ARCH=riscv CROSS_COMPILE=$CROSS O=$OUT/kbuild tinyconfig >/dev/null
cat $REPO/sw/linux/xnpu.config | sed "s|CONFIG_INITRAMFS_SOURCE=.*|CONFIG_INITRAMFS_SOURCE=\"$R $OUT/initramfs.list\"|; s|loglevel=7|loglevel=${KLOGLEVEL:-7}|" > $OUT/frag.config
# KCONFIG_EXTRA: extra config lines for this build only (e.g. debugging options for RTL boots)
[ -n "$KCONFIG_EXTRA" ] && printf "%s\n" "$KCONFIG_EXTRA" >> $OUT/frag.config
scripts/kconfig/merge_config.sh -m -O $OUT/kbuild $OUT/kbuild/.config $OUT/frag.config >/dev/null
make ARCH=riscv CROSS_COMPILE=$CROSS O=$OUT/kbuild olddefconfig >/dev/null
make ARCH=riscv CROSS_COMPILE=$CROSS O=$OUT/kbuild -j$J Image > $OUT/kbuild.log 2>&1 || (tail -30 $OUT/kbuild.log; false)
ls -la $OUT/kbuild/arch/riscv/boot/Image

# ---- device tree from the Chipyard build (CONFIG=spike: the ISS passes its own DTB)
FDTARG=""
if [ "$CONFIG" != "spike" ]; then
DTS=$(ls $HOME/work/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$CONFIG/gen-collateral/*.dts 2>/dev/null | head -1)
[ -z "$DTS" ] && DTS=$(ls $HOME/work/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$CONFIG/*.dts | head -1)
DTC=$(command -v dtc || echo $HOME/work/chipyard/.conda-env/bin/dtc)
# OpenSBI programs the UART divisor from current-speed (default 115200); match the config's initBaudRate
BAUD=$(grep -o 'WithUARTInitBaudRate(BigInt([0-9]*' $REPO/npu/rtl/chipyard/NpuConfigs.scala | head -1 | grep -o '[0-9]*$')
case "$CONFIG" in *LinuxConfig) ;; *) BAUD=;; esac; [ -n "$BAUD" ] || BAUD=115200
sed "s|compatible = \"sifive,uart0\";|compatible = \"sifive,uart0\"; current-speed = <$BAUD>;|" $DTS > $OUT/soc.dts
# SIM_TIMEBASE: advertise a slower timebase than mtime really ticks at, so kernel sleeps and
# timer ticks cost proportionally fewer simulated cycles (RTL simulation only)
[ -n "$SIM_TIMEBASE" ] && sed -i "s|timebase-frequency = <[0-9]*>|timebase-frequency = <$SIM_TIMEBASE>|" $OUT/soc.dts
# PMEM="<base> <size>" (hex): RAM ends at <base>; [base, base+size) becomes a pmem-region (FPGA: model images
# written by the host, mounted with DAX by /init)
if [ -n "$PMEM" ]; then python3 - $OUT/soc.dts $PMEM <<'PY'
import re, sys
p, base, size = sys.argv[1], int(sys.argv[2], 0), int(sys.argv[3], 0)
s = open(p).read()
cells = lambda v, n: " ".join("0x%x" % ((v >> (32 * (n - 1 - i))) & 0xffffffff) for i in range(n))
m = re.search(r"memory@80000000 \{[^}]*?reg = <([^>]*)>", s, re.S)
n = len(m.group(1).split()) // 2
s = s[:m.start(1)] + cells(0x80000000, n) + " " + cells(base - 0x80000000, n) + s[m.end(1):]
node = "\tpmem@%x {\n\t\tcompatible = \"pmem-region\";\n\t\treg = <%s %s>;\n\t};\n" % (base, cells(base, n), cells(size, n))
i = s.rindex("};")
s = s[:i] + node + s[i:]
open(p, "w").write(s)
PY
fi
# RNG_SEED=1: a bootloader-provided seed in /chosen initialises the kernel CRNG at boot (getrandom(), i.e.
# CPython's os.urandom, would otherwise wait for jitter entropy from a 1 MHz timebase on a 50 MHz FPGA core)
if [ -n "$RNG_SEED" ]; then python3 - $OUT/soc.dts <<'PY'
import os, re, sys
p = sys.argv[1]; s = open(p).read()
seed = "\trng-seed = <%s>;\n" % " ".join("0x%08x" % int.from_bytes(os.urandom(4), "little") for _ in range(16))
if re.search(r"chosen \{", s): s = re.sub(r"(chosen \{\n)", lambda m: m.group(1) + "\t" + seed, s, count=1)
else: i = s.rindex("};"); s = s[:i] + "\tchosen {\n\t" + seed + "\t};\n" + s[i:]
open(p, "w").write(s)
PY
fi
$DTC -I dts -O dtb -o $OUT/soc.dtb $OUT/soc.dts
echo "DTS: $DTS"
FDTARG="FW_FDT_PATH=$OUT/soc.dtb"
fi

# ---- OpenSBI fw_payload
cd $W/opensbi
make CROSS_COMPILE=$CROSS PLATFORM=generic FW_PIC=n FW_TEXT_START=0x80000000 O=$OUT/opensbi FW_PAYLOAD_PATH=$OUT/kbuild/arch/riscv/boot/Image \
     $FDTARG FW_PAYLOAD_OFFSET=0x200000 -j$J > $OUT/opensbi.log 2>&1 || (tail -20 $OUT/opensbi.log; false)
cp $OUT/opensbi/platform/generic/firmware/fw_payload.elf $OUT/fw_payload.elf
ls -la $OUT/fw_payload.elf
