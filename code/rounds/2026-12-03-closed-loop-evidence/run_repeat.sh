#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
[[ $# -ge 1 && $# -le 2 && $1 = /* ]]
out=$1
mode=${2:-all}
[[ $mode = all || $mode = static ]]
mkdir -- "$out"
if [[ $mode = all ]]; then
    bash "$here/../2026-12-03-frozen-descending-loop/run.sh" "$out/closed_loop"
fi
mkdir -- "$out/static"
py=/root/doom/.venv/bin/python
export PYTHONPATH=/root/doom-r6/.r6-deps
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" "$here/decoder_audit.py" "$out/decoder_tests.json"
"$py" "$here/../2026-12-01-gpu-gameplay-r6/guard.py" "$out/static/resources.jsonl" 300 \
    "$py" "$here/static_control.py" "$out/static" 2>&1 | tee "$out/static/console.log"
