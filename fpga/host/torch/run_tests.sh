#!/bin/sh
# Inside the Debian chroot on the FPGA SoC: import torch + torch_npu, an NPU matmul, the 27-kernel bit-exactness set,
# the per-op digests, the torch_npu kernel unit tests, and (when the image carries the model) Qwen3.5-0.8B W4A8
# greedy generation on device "npu"
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8
export TORCH_NPU_DIR=/opt/torch_npu PYTHONPATH=/opt/torch_npu PYTHONDONTWRITEBYTECODE=1
t() { echo "=== [$(cut -d' ' -f1 /proc/uptime) s] $*"; }
t "$(uname -m) $(python3 --version)"; head -2 /proc/meminfo
t "import torch, torch_npu"
python3 -c 'import time; t=time.time(); import torch, torch_npu; print("torch", torch.__version__, "torch_npu ok", round(time.time()-t,1), "s")'
t "matmul"; python3 /opt/tests/matmul.py
t "bitexact"; python3 /opt/tests/bitexact.py
t "opdiff"; (cd /opt/tests && python3 opdiff.py)
# the native-kernel unit tests vs PyTorch CPU (strided views, non-last-dim row ops, K-split GEMMs, ...)
t "kernel tests"; (cd /opt/torch_npu && python3 -m pytest -q -p no:cacheprovider tests/test_kernels.py 2>&1 | tail -15)
if [ -d /opt/model ]; then
  t "e2e Qwen3.5-0.8B w4a8 ${E2E_TOKENS:-8} tokens"
  PYTHONPATH=/opt/py-tf519:/opt/torch_npu HF_HUB_OFFLINE=1 python3 /opt/tests/e2e_riscv.py --model /opt/model --runs w4a8 \
    --tokens ${E2E_TOKENS:-8} --ref /opt/ref/e2e_Qwen3.5-0.8B.json --out /tmp/e2e.json
  t "e2e json"; python3 /opt/tests/show_e2e.py
fi
t "torch done"
