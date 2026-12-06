#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
stage=$1
cap=$2
shift 2
[[ $stage =~ ^[a-zA-Z0-9_-]+$ ]]
root=$(realpath ../..)
out="$root/runs"
py=/root/doom/.venv/bin/python
deadline=$(cat "$out/experiment_deadline_epoch")
seconds=$("$py" -c 'import sys,time; t=min(float(sys.argv[1]),float(sys.argv[2])-time.time()); assert t>0,"R10 experiment cutoff reached"; print(t)' "$cap" "$deadline")
export PYTHONPATH="/root/doom-r6/.r6-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$py" ../2026-12-01-gpu-gameplay-r6/guard.py "$out/${stage}_resources.jsonl" "$seconds" "$py" "$@" 2>&1 | tee "$out/${stage}_console.log"
