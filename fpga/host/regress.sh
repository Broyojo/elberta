#!/bin/bash
# On-board version of scripts/rtl_regress: the bare-metal npu-llm tiny Qwen3.5 (8 greedy tokens must equal the RTL
# simulation / host emulation tokens) and the bare-metal NPU tests, each loaded over PCIe and served by the HTIF host.
#   host/regress.sh [files dir]        (on the laptop, after vcu128.py program <bit>)
F=${1:-files}
H=$(dirname "$0")/vcu128.py
EXPECT="73 489 503 405 782 509 490 889"
rc=0
echo "== npu-llm tiny2"
out=$(python3 $H run $F/npu-llm-bm-tiny2.riscv -t 1200 --no-uart 2>&1); echo "$out" | grep -vE '^$' | tail -6
echo "$out" | grep -q "^$EXPECT" && echo "TOKENS MATCH" || { echo "TOKENS DIFFER (expected $EXPECT)"; rc=1; }
for t in test_hello test_copy test_gemm test_vec test_mlp test_waitr ${KSPLIT:+test_ksplit} ${AKM:+test_akm} ${VENG:+test_veng}; do
  echo "== $t"
  out=$(python3 $H run $F/$t.riscv -t 600 --no-uart 2>&1); r=$?
  echo "$out" | grep -vE '^$' | tail -5
  [ $r -eq 0 ] || { echo "EXIT $r"; rc=1; }
done
echo "== overall: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
