#!/usr/bin/env bash
set -euo pipefail
stage=$1
limit=$2
shift 2
cd -- "$(dirname -- "$0")"
root=$(realpath ../..)
case "$stage" in ''|*[!a-zA-Z0-9_-]*) exit 64 ;; esac
py=/root/doom/.venv/bin/python
r6=${R7_R6_ROOT:-/root/doom-r6}
out="$root/runs"
mkdir -p "$out"
touch -- "$out/.budget_lock"
(
    flock -x 9
    if [ ! -f "$out/deadline_epoch" ]; then
        "$py" -c 'import time; print(time.time()+7200)' > "$out/deadline_epoch"
    fi
) 9<>"$out/.budget_lock"
limit=$("$py" -c 'from pathlib import Path; import sys,time; n=min(float(sys.argv[1]),float(Path(sys.argv[2]).read_text())-time.time()); assert n>0, "R7 wall-clock deadline reached"; print(n)' "$limit" "$out/deadline_epoch")
export PYTHONPATH="$r6/.r6-deps"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $1 == train.py && -f "$out/compact_transport_enabled.json" ]]; then
    capture=false
    for arg in "$@"; do
        if [[ $arg == --capture ]]; then capture=true; fi
    done
    if ! "$capture"; then
        shift
        set -- fast_transport.py "$@"
    fi
fi
set -o noclobber
exec "$py" ../2026-12-01-gpu-gameplay-r6/guard.py "$out/${stage}_resources.jsonl" "$limit" "$py" "$@" > "$out/${stage}_console.log" 2>&1
