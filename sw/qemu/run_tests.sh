#!/bin/bash
# Run the NPU software stack inside riscv64 Linux userspace (qemu-riscv64 + Xnpu):
#   1. xnpu_smoke   every Xnpu instruction via inline asm (built with the rootfs gcc)
#   2. test_libnpu  sw/libnpu unit test (built natively by build_torch_npu.sh)
#   3. pytest       sw/torch_npu/tests/test_kernels.py + test_coverage_e2e.py [PYTEST_ARGS]
#                   (test_descriptor_trace deselected: the per-descriptor trace is a
#                   host-emulation-only hook; test_opinfo_subset runs under --proot
#                   because it spawns a child python)
#   3c. bitexact    sw/qemu/tests/bitexact.py: output digests of 27 native kernels must equal
#                   the host-emulation digests in reports/bitexact_host_arm64.json
#   4. e2e          sw/qemu/tests/e2e_riscv.py [E2E_ARGS]   (skipped unless E2E=1)
# Each step also runs once with QEMU_XNPU=0 where cheap, to show that the
# binaries really execute custom-0 instructions (SIGILL without the patch).
# Xnpu instruction/descriptor counts per process go to WORK/xnpu_stats.jsonl.
#
#   sw/qemu/run_tests.sh [WORK]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
WORK="${1:-$ROOT/build/qemu}"
WORK="$(cd "$WORK" && pwd)"
S="$WORK/src"
export XNPU_WORK="$WORK" XNPU_STATS="$WORK/xnpu_stats.jsonl"
export PYTHONPATH="$S/sw/torch_npu${PYTHONPATH:+:$PYTHONPATH}"   # riscv64 torch_npu build (also for child pythons)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"    # guest PyTorch CPU threads (emulated)
export XNPU_THREADS="${XNPU_THREADS:-12}"         # host threads of the NPU model
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"  # no spinning OpenMP workers (guest and host share the env)
RV="$HERE/rv"
rc=0
step() { echo; echo "=== $*"; }
timed() {
  local t0 r ms; t0=$(date +%s%N); "$@"; r=$?; ms=$(( ($(date +%s%N) - t0) / 1000000 ))
  echo "--- exit $r, $((ms / 1000)).$(printf %03d $((ms % 1000))) s"; return $r
}

step "qemu"; "$WORK/bin/qemu-riscv64" --version | head -1

step "1. xnpu_smoke"
mkdir -p "$WORK/tests"
"$RV" --proot gcc -O2 -I"$ROOT/sw/libnpu" -I"$ROOT/npu/include" "$HERE/tests/xnpu_smoke.c" -o "$WORK/tests/xnpu_smoke" || rc=1
timed "$RV" "$WORK/tests/xnpu_smoke" || rc=1
(ulimit -c 0; QEMU_XNPU=0 exec "$RV" "$WORK/tests/xnpu_smoke" >/dev/null 2>&1); echo "with QEMU_XNPU=0: exit $? (132 = SIGILL expected)"

step "2. test_libnpu"
timed "$RV" "$S/sw/libnpu/build-riscv/test_libnpu" || rc=1
(ulimit -c 0; QEMU_XNPU=0 exec "$RV" "$S/sw/libnpu/build-riscv/test_libnpu" >/dev/null 2>&1); echo "with QEMU_XNPU=0: exit $? (132 = SIGILL expected)"

step "3a. pytest test_kernels.py + tiny LLM ${PYTEST_ARGS:-}"
(cd "$S/sw/torch_npu" && timed "$RV" python3 -m pytest -q -p no:cacheprovider tests/test_kernels.py \
   tests/test_coverage_e2e.py::test_tiny_llm_generate_npu_matches_cpu --deselect tests/test_kernels.py::test_descriptor_trace \
   ${PYTEST_ARGS:-}) || rc=1
step "3b. pytest test_coverage_e2e.py::test_opinfo_subset (proot)"
(cd "$S/sw/torch_npu" && timed "$RV" --proot python3 -m pytest -q -p no:cacheprovider \
   tests/test_coverage_e2e.py::test_opinfo_subset) || rc=1

step "3c. bitexact (riscv64 Xnpu vs host-emulation digests)"
TORCH_NPU_DIR="$S/sw/torch_npu" timed "$RV" python3 "$HERE/tests/bitexact.py" --json "$WORK/bitexact_riscv64.json" || rc=1
python3 - "$HERE/reports/bitexact_host_arm64.json" "$WORK/bitexact_riscv64.json" <<'PY' || rc=1
import json, sys
h, r = (json.load(open(f))["results"] for f in sys.argv[1:3])
bad = [k for k in h if h[k]["sha"] != r.get(k, {}).get("sha")]
print("bitexact: %d/%d identical to host emulation%s" % (len(h) - len(bad), len(h), (": differ " + ", ".join(bad)) if bad else ""))
sys.exit(1 if bad else 0)
PY

if [ "${E2E:-0}" = 1 ]; then
  step "4. e2e ${E2E_ARGS:-}"
  TORCH_NPU_DIR="$S/sw/torch_npu" timed "$RV" python3 "$HERE/tests/e2e_riscv.py" ${E2E_ARGS:-} || rc=1
fi
echo; echo "overall: $([ $rc = 0 ] && echo OK || echo FAILED)"
exit $rc
