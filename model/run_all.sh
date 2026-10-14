#!/bin/bash
# Re-run the design-space exploration and design study for every model, then rebuild figures and the report.
#   model/run_all.sh            (acceptance rates from eval/reports/acceptance.json when present, else 0.75)
set -e
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}
ACC=../eval/reports/acceptance.json
alpha() { $PY -c "import json,sys; d=json.load(open('$ACC')) if __import__('os').path.exists('$ACC') else {}; print(d.get('$1', {}).get('alpha', 0.75) if isinstance(d.get('$1'), dict) else d.get('$1', 0.75))"; }
for pair in qwen3.5-9b:runs_dse_qwen9b.json qwen3.5-4b:runs_dse_qwen3.5-4b.json gemma-4-12b:runs_dse_gemma-4-12b.json \
            qwen3-8b:runs_dse_qwen3-8b.json qwen3.5-2b:runs_dse_qwen3.5-2b.json; do
  m=${pair%%:*}; out=${pair#*:}; a=$(alpha $m)
  echo "== $m (alpha $a)"
  $PY dse.py --model $m --alpha $a --out $out | head -3
  $PY study.py --model $m --alpha $a --rows $out
done
$PY plots.py runs_dse_qwen9b.json ../docs/figures/qwen9b
$PY silicon.py
$PY report_html.py
