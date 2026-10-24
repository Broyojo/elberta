#!/bin/bash
# Pack model files and a run script into an ext4 image for the 12 GB FPGA build's pmem region (/models on the SoC,
# mounted with DAX; /init runs /models/run.sh).
#   mkmodels.sh <image> <run.sh> <files...>
#   vcu128.py boot linux-big.elf --load <image>@0x180000000 --until "init done"
# bigalloc with 2 MB clusters: every file extent starts on a 2 MB boundary of the (2 MB-aligned) pmem region, so DAX
# maps the weights with 2 MB pages and the NPU walks one page table entry per 2 MB, not per 4 KB.  (The earlier stripe
# hints, -E stride=512,stripe_width=512, are ignored by mke2fs -d: a 2B model's extents were 359 blocks off.)
set -e
IMG=$1; RUN=$2; shift 2
D=$(mktemp -d); trap "rm -rf $D" EXIT
for f in "$@"; do ln "$f" $D/ 2>/dev/null || cp "$f" $D/; done
cp "$RUN" $D/run.sh; chmod +x $D/run.sh
MB=$(( $(du -Lsm $D | cut -f1) * 11 / 10 + 64 ))
[ $MB -le 8192 ] || { echo "image $MB MB > 8 GB pmem region"; exit 1; }
rm -f $IMG
mke2fs -q -t ext4 -b 4096 -O ^has_journal,bigalloc -C 2M -d $D $IMG ${MB}M
echo "$IMG: $MB MB"
