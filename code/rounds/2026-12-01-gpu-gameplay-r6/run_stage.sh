#!/usr/bin/env bash
set -euo pipefail

stage=$1
limit=$2
shift 2
cd -- "$(dirname -- "$0")"
root=$(realpath ../..)
case "$stage" in
    ''|*[!a-zA-Z0-9_-]*) exit 64 ;;
esac
export PYTHONPATH="$root/.r6-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python=/root/doom/.venv/bin/python
mkdir -p "$root/runs"
set -o noclobber
exec "$python" guard.py "$root/runs/${stage}_resources.jsonl" "$limit" "$python" "$@" \
    > "$root/runs/${stage}_console.log" 2>&1
