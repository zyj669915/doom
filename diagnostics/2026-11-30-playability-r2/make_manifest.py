"""Build manifest.json for this round's diagnostic directory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {"numba_cache", "__pycache__", ".venv"}
ROLES = {
    "RETINA_AUDIT.md": "report", "OPEN_LOOP_IDENTIFICATION.md": "report",
    "DECODER_RESULTS.md": "report", "GAMEPLAY_BENCHMARK.md": "report",
    "BIOLOGICAL_PATHWAY_AUDIT.md": "report", "DYNAMICS_RESULTS.md": "report",
    "TRAINING_READINESS.md": "report", "TASK_STATUS.md": "report",
    "NEXT_DECISION.md": "decision", "commands.txt": "commands",
    "CODE_VERSIONS.md": "version_note",
}
FORBIDDEN = {"dbg.wad", "left_panel.wad", "right_panel.wad", "_vizdoom.ini"}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def role(rel):
    name = rel.name
    if name in ROLES:
        return ROLES[name]
    if rel.suffix == ".csv":
        return "data"
    if "/copies/" in str(rel):
        return "source_actual_run" if "arm_D" in str(rel) else "source_baseline"
    if "/runs/" in str(rel):
        if name in {"gate.json", "process.json", "resource.json"}:
            return "runtime_record"
        if name.endswith(".npz"):
            return "raw_trace"
        if name.endswith(".json"):
            return "result"
        if name.endswith(".wad"):
            return "stimulus_asset"
        return "evidence"
    return "source_experiment"


def main():
    entries = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        rel = p.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.name in FORBIDDEN:
            continue
        if p.name == "manifest.json":
            continue
        entries.append({"path": str(rel).replace("\\", "/"), "sha256": sha(p),
                        "bytes": p.stat().st_size, "role": role(rel),
                        "version": "arm_D" if "arm_D" in str(rel) else ""})
    total = sum(e["bytes"] for e in entries)
    out = {"schema": "diagnostic_package_v1", "created": "2026-11-30",
           "root": "diagnostics/2026-11-30-playability-r2",
           "file_count": len(entries), "total_bytes": total,
           "actual_run_version": "copies/arm_D/live",
           "baseline_version": "copies/arm_A/live",
           "excluded": ["numba_cache", "__pycache__", "dbg.wad", "left_panel.wad",
                        "right_panel.wad", "_vizdoom.ini", "graph.npz", "official feather", ".venv"],
           "entries": entries}
    with (ROOT / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(len(entries), total)


if __name__ == "__main__":
    main()
