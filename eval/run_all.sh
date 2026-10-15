#!/bin/bash
# Full evaluation pipeline (as run on the EIC server; see eval/reports/quality.md).
# Each "lane" is pinned to one NUMA socket (20 physical cores) with taskset:
#   bash eval/run_all.sh <lane> <step...>
# e.g. bash eval/run_all.sh 1 calib:qwen3.5-9b ppl:qwen3.5-9b:40:fp32,w8_a8_kv8,...
set -u
cd "$(dirname "$0")"
export LD_LIBRARY_PATH=$HOME/opt/chipenv/lib
PY=$HOME/opt/chipenv/bin/python
lane=$1; shift
T=${T:-16}                          # threads per lane (server is shared: keep the total <= 32)
cpus=$(seq -s, $lane 4 $((lane + 4 * (T - 1))))   # T physical cores of socket <lane> (siblings are +80)
run() { echo "[$(date +%T)] lane$lane: $*"; taskset -c $cpus $PY "$@"; }
for step in "$@"; do
  IFS=: read -r kind a b c d <<< "$step"
  case $kind in
    calib) run calib.py --model $a --threads $T ;;
    ppl)   run run_ppl.py --model $a --windows $b --threads $T --configs ${c//,/ } ${d:+--base-from $d} ;;
    chat)  run run_ppl.py --data chat --model $a --windows $b --threads $T --configs ${c//,/ } ${d:+--base-from $d} ;;
    gen)   run spec_accept.py gen --model $a --config $b --threads $T ;;
    spec)  run spec_accept.py eval --model $a --config $b ${c:+--gen-config $c} ${d:+$d} --threads $T ;;
    gsm)   run gsm8k.py --model $a --config $b --n ${c:-200} --threads $T ;;
    qat)   run probe_qat.py $a ;;
    link)  ln -sf "$a" "runs/$b" ;;
    dbgchat) NPU_DATA=chat run debug_cfg.py $a $b $c $T ${d//,/ } ;;
    *) echo "unknown step $step" ;;
  esac
done
echo "[$(date +%T)] lane$lane done"
