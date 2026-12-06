#!/usr/bin/env bash
# Start a new bounded headless autonomous game replay from a packaged checkpoint.
set -euo pipefail
cd -- "$(dirname -- "$0")"
out=$(realpath -m -- "$1")
checkpoint=$(realpath -- "$2")
mission=${3:-static,moving,active}
if [ -e "$out" ]; then
    printf '%s\n' "The output path already exists: $out" >&2
    exit 64
fi
mkdir -p -- "$(dirname -- "$out")"
r6=${R7_R6_ROOT:-/root/doom-r6}
py=${R7_PYTHON:-/root/doom/.venv/bin/python}
export PYTHONPATH="$r6/.r6-deps" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "$py" ../2026-12-01-gpu-gameplay-r6/guard.py "$out.resources.jsonl" 180 \
    "$py" train.py evaluate "$out" --input neural --split test --scenes "$mission" \
    --model "$checkpoint" --capture
