#!/bin/bash
# Linux for the VCU128 prototype (on eic), interactive shell at the end of /init.
#   build_fpga.sh NpuFpgaConfig       2 GB DDR4 build: NPU tests + npu-llm + the tiny Qwen3.5 model in the initramfs
#   build_fpga.sh NpuFpgaBigConfig    12 GB build: 4 GB RAM + 8 GB pmem region at 0x1_8000_0000 for model images
#                                     (fpga/host/mkmodels.sh), mounted with DAX on /models; runs /models/run.sh
#   build_fpga.sh NpuFpgaPerfConfig torch  the same with the kernel options PyTorch needs (fpga/host/mktorch.sh image)
set -e
CONFIG=${1:-NpuFpgaConfig}
REPO=$HOME/edge-llm-soc
cd $REPO
make -s -C sw/linux/apps >/dev/null
APPS="sw/linux/apps/build/npu_gemm sw/linux/apps/build/npu_mlp sw/linux/apps/build/npu_vec sw/npu_llm/build/riscv/npu-llm"
if [ "$2" = torch ]; then
  # PyTorch build: the pmem image holds a Debian riscv64 tree (fpga/host/mktorch.sh) that /models/run.sh chroots into;
  # the kernel gains what CPython/PyTorch expect (as sw/linux/spike_torch.sh)
  KX="$(grep -v '^#' sw/linux/fpga_pmem.config)
$(sed -n "/^  KX='/,/'\$/p" sw/linux/spike_torch.sh | sed "s/^  KX='//; s/'\$//" | grep -v INITRAMFS)"
  OUTSUFFIX=-torch INIT_SHELL=1 KLOGLEVEL=5 RNG_SEED=1 KCONFIG_EXTRA="$KX" PMEM="0x180000000 0x200000000" \
    exec bash sw/linux/build.sh $CONFIG $APPS
fi
case $CONFIG in
  *Big*|*Perf*) APPS="$APPS sw/linux/apps/build/dax_probe"; OUTSUFFIX=-pmem INIT_SHELL=1 KLOGLEVEL=5 KCONFIG_EXTRA="$(grep -v '^#' sw/linux/fpga_pmem.config)" \
           PMEM="0x180000000 0x200000000" bash sw/linux/build.sh $CONFIG $APPS ;;
  *) T=$HOME/work/fpga_rootfs; mkdir -p $T; cp $HOME/work/tiny/tiny2-q4.npullm $T/
     printf '#!/bin/sh\n# tiny Qwen3.5 (random weights), as the bare-metal RTL regression: 5 prompt ids, 8 greedy tokens\n/bin/npu-llm /bin/tiny2-q4.npullm --prompt-ids 760,312,314,1000,7 -n 8 --ctx 128\n' > $T/npu_llm_tiny2
     chmod +x $T/npu_llm_tiny2
     INIT_SHELL=1 KLOGLEVEL=5 bash sw/linux/build.sh $CONFIG $APPS $T/tiny2-q4.npullm $T/npu_llm_tiny2 ;;
esac
