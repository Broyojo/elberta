#!/bin/sh
# Debug run (mktorch.sh with TESTS=debug_tests.sh): x.abs() + 1 under libnpu's submit debug knobs
export PATH=/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin HOME=/root LANG=C.UTF-8 LC_ALL=C.UTF-8
export TORCH_NPU_DIR=/opt/torch_npu PYTHONPATH=/opt/torch_npu PYTHONDONTWRITEBYTECODE=1
cd /opt/tests
for v in "NPU_DBG_STATUS=1" "NPU_DBG_STATUS=1 NPU_DBG_POST=2000000" "NPU_DBG_STATUS=1 NPU_DBG_PRE=2000000" \
         "NPU_DBG_STATUS=1 NPU_DBG_REFENCE=1" "NPU_DBG_STATUS=1 NPU_TRACE_DESCS=1"; do
  echo "=== [$(cut -d' ' -f1 /proc/uptime) s] $v"
  env $v python3 history.py 2>&1 | grep -v "^desc " | sed "s/^/[$v] /"
done
echo "=== [$(cut -d' ' -f1 /proc/uptime) s] torch done"
