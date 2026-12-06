#!/usr/bin/env bash
set -euo pipefail
[[ $# -eq 1 && $1 = /* ]]
checkout=${DOOM_CLOSED_AUDIT_ROOT:-/root/doom-closed-audit}
exec bash "$checkout/diagnostics/2026-12-03-closed-loop-evidence/run_repeat.sh" "$1"
