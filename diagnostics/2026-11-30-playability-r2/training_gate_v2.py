"""Hardened internal-plasticity admission gate (engineering branch).

Nothing here trains weights. The point is that the inherited
``training_admission`` only inspects caller-provided booleans and a truthy
``evidence_sha256`` string; it never opens a file, never re-hashes, never
checks the run version or the verdict. This gate closes those holes so a
future internal-learning run cannot be authorised by a stub dict.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_admission_v2(evidence, current_version, gate_config_sha):
    for channel in ("turn", "forward", "attack"):
        ch = evidence.get(channel, {})
        for key in ("verified_neural_channel", "independent", "matched_controls_passed"):
            if ch.get(key) is not True:
                raise PermissionError(f"{channel}: {key} is not True")
        if ch.get("verdict") != "PASS":
            raise PermissionError(f"{channel}: verdict is not PASS")
        if ch.get("run_version") != current_version:
            raise PermissionError(f"{channel}: run_version mismatch")
        if ch.get("gate_config_sha256") != gate_config_sha:
            raise PermissionError(f"{channel}: gate config hash mismatch")
        files = ch.get("files") or []
        expected = ch.get("files_sha256") or {}
        if not files or set(files) != set(expected):
            raise PermissionError(f"{channel}: evidence files/hashes not paired")
        for f in files:
            p = Path(f)
            if not p.is_file():
                raise PermissionError(f"{channel}: evidence file missing: {f}")
            if _sha(p) != expected[f]:
                raise PermissionError(f"{channel}: evidence hash mismatch: {f}")
        if len(files) < 2:
            raise PermissionError(f"{channel}: need at least one run log and one control log")
    return True
