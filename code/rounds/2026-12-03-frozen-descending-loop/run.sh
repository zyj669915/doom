#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
[[ $# -eq 1 && $1 = /* ]]
out=$1
mkdir -- "$out"
py=/root/doom/.venv/bin/python
export PYTHONPATH=/root/doom-r6/.r6-deps
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$py" ../2026-12-01-gpu-gameplay-r6/guard.py "$out/resources.jsonl" 720 \
    "$py" closed_loop.py "$out" 2>&1 | tee "$out/console.log"
