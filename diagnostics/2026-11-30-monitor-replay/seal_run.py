"""Verify delivered evidence, recheck protected inputs, and seal the run."""
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
from continuation_inputs import PRIOR, read, sha
from prepare_copies import write_json

ROOTS = {"main": Path(r"D:\doom"), "runtime": Path(r"D:\fly\doomfly"), "upstream": Path(r"D:\doomfly")}


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], encoding="utf-8").strip()


def main():
    parent = read(PRIOR / "manifest.json")
    for file, digest in parent["artifacts_sha256"].items():
        assert sha(PRIOR / file) == digest, file
    assert set(parent["artifacts_sha256"]) == {str(x.relative_to(PRIOR)) for x in PRIOR.rglob("*")
                                                if x.is_file() and x.name != "manifest.json"}
    protected = {}
    for name, rec in parent["protected_data"].items():
        path = Path(name)
        if "sha256" in rec:
            dig = sha(path)
            assert dig == rec["sha256"], name
            protected[name] = {"sha256": dig, "matches_previous": True}
        else:
            st = path.stat()
            assert st.st_ino == rec["file_id"] and st.st_size == rec["size_bytes"], name
            protected[name] = {"same_file_and_size": True, "sha256_recomputed": False}
    git_info = {}
    for label, root in ROOTS.items():
        before = RUN / f"{label}-before.txt"
        old = before.read_text(encoding="utf-8").strip() if before.exists() else ""
        actual = git(root, "status", "--porcelain=v1", "--untracked-files=all", "--", ".",
                     ":(exclude)diagnostics/2026-11-30-monitor-replay")
        assert actual == old, str(root)
        git_info[label] = {"head": git(root, "rev-parse", "HEAD"), "matches_before": True}

    qual = read(RUN / "monitor_tests.json")
    process = read(RUN / "replay_process_status.json")
    replay = read(RUN / "replay_summary.json")
    audit = read(RUN / "replay_audit.json")
    monitor = process["monitor"]
    assert qual["status"] == "VERIFIED" and len(qual["tests"]) == 7
    assert monitor["sample_count"] == 23 and not monitor["stop_requested"]
    snapshots = sorted((RUN / "replay_resource_trace.samples").glob("*.json"))
    assert len(snapshots) == 23 and all(read(x)["sequence"] == i for i, x in enumerate(snapshots, 1))
    assert read(snapshots[-1])["active"] is False
    assert replay["status"] == "UNVERIFIED"
    assert replay["eligible_motion_holdout_pairs"] == {"mi1": [4, 5, 7], "tm3": [4, 5, 6, 7]}
    assert audit["complete_motion_inputs"] == 4 and audit["complete_motion_replays"] == 12
    assert all(v["pass"] for v in replay["natural_comparisons"].values())
    assert audit["trace_rows"] == 332800
    assert int((RUN / "replay_exit_code.txt").read_text()) == process["routine_exit_code"] == 3
    with (RUN / "replay_results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 416 and all(int(x["spikes"]) == 0 for x in rows)
    missing = [r for r in audit["coverage_evidence"] if r["pair"] == 6 and r["target_type"] == "mi1"]
    assert len(missing) == 8 and all(x["l1_edge_events"] == 0 and x["r1_spikes"] > 0 for x in missing)
    deliverables = ("MONITOR_DIAGNOSIS.md", "monitor_tests.json", "monitor.patch",
                    "replay_results.csv", "replay_trace.csv", "replay_verdict.md",
                    "NEXT_DECISION.md", "commands.txt")
    assert all((RUN / p).is_file() for p in deliverables)
    files = {str(p.relative_to(RUN)): sha(p) for p in RUN.rglob("*")
             if p.is_file() and p.name != "manifest.json"}
    write_json(RUN / "manifest.json", {"run_id": RUN.name, "timezone": "Asia/Shanghai",
        "parent_run": str(PRIOR), "parent_manifest_sha256": sha(PRIOR / "manifest.json"),
        "parent_artifact_count": len(parent["artifacts_sha256"]), "workspaces": git_info,
        "protected_files": protected, "locked_inputs": read(RUN / "locked_inputs.json"),
        "science": {"operational_window_capture": "VERIFIED", "monitor": "VERIFIED",
                    "motion_delivery_coverage": "FAILED", "motion_timing_transfer": "UNVERIFIED",
                    "complete_capture_windows": 4, "complete_ABC_replay_windows": 12,
                    "static_capture_reused": True, "heldout_pairs": replay["eligible_motion_holdout_pairs"],
                    "preregistered_score_evaluated": False, "routine_exit_code": 3},
        "wall_seconds": process["elapsed_wall_s"], "resource_samples": len(snapshots),
        "runtime": {"python": sys.version,
                    "dependencies": {k: version(k) for k in ("numpy", "numba", "brian2", "vizdoom")}},
        "deliverables": [*deliverables, "manifest.json"], "artifacts_sha256": files})
    print("VERIFIED locked inputs, 23 monitor snapshots, scientific stop and", len(files), "files")


if __name__ == "__main__":
    main()
