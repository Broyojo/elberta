#!/bin/bash
# Linux for the VCU128 prototype (on eic), interactive shell at the end of /init.
#   build_fpga.sh NpuFpgaConfig       2 GB DDR4 build: NPU tests + npu-llm + the tiny Qwen3.5 model in the initramfs
#   build_fpga.sh NpuFpgaBigConfig    12 GB build: 4 GB RAM + 8 GB pmem region at 0x1_8000_0000 for model images
#                                     (fpga/host/mkmodels.sh), mounted with DAX on /models; runs /models/run.sh
set -e
CONFIG=${1:-NpuFpgaConfig}
REPO=$HOME/edge-llm-soc
cd $REPO
make -s -C sw/linux/apps >/dev/null
APPS="sw/linux/apps/build/npu_gemm sw/linux/apps/build/npu_mlp sw/linux/apps/build/npu_vec sw/npu_llm/build/riscv/npu-llm"
case $CONFIG in
  *Big*|*Perf*) APPS="$APPS sw/linux/apps/build/dax_probe"; OUTSUFFIX=-pmem INIT_SHELL=1 KLOGLEVEL=5 KCONFIG_EXTRA="$(grep -v '^#' sw/linux/fpga_pmem.config)" \
           PMEM="0x180000000 0x200000000" bash sw/linux/build.sh $CONFIG $APPS ;;
  *) T=$HOME/work/fpga_rootfs; mkdir -p $T; cp $HOME/work/tiny/tiny2-q4.npullm $T/
     printf '#!/bin/sh\n# tiny Qwen3.5 (random weights), as the bare-metal RTL regression: 5 prompt ids, 8 greedy tokens\n/bin/npu-llm /bin/tiny2-q4.npullm --prompt-ids 760,312,314,1000,7 -n 8 --ctx 128\n' > $T/npu_llm_tiny2
     chmod +x $T/npu_llm_tiny2
     INIT_SHELL=1 KLOGLEVEL=5 bash sw/linux/build.sh $CONFIG $APPS $T/tiny2-q4.npullm $T/npu_llm_tiny2 ;;
esac
