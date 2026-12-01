"""Seal the new run and reconcile current source and protected data hashes."""
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_copies import CONFIG, DATA, GRAPH, MAIN, OLD, RUN, RUNTIME, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], encoding="utf-8").strip()


def main():
    upstream = Path(r"D:\doomfly")
    snapshot = Path(r"D:\fly\brain-snapshot\v0-original\malecns_v1")
    base = read(OLD / "baseline_manifest.json")
    old = read(OLD / "asset_audit.json")["runtime_hashes"]
    assets = {}
    for key, info in old.items():
        path = Path(key)
        if not path.is_file():
            raise FileNotFoundError(path)
        st = path.stat()
        rec = {"size_bytes": st.st_size, "file_id": st.st_ino, "links": st.st_nlink}
        if "sha256" in info:
            observed = sha(path)
            matches = observed == info["sha256"]
            rec |= {"sha256": observed, "historical_sha256_match": matches}
            if not matches:
                raise ValueError(f"protected file checksum changed: {path}")
        else:
            rec |= {"historical_expected_sha256": info["expected_sha256"],
                    "sha256_recomputed": False, "same_file_identity_and_size":
                    st.st_ino == info["file_id"] and st.st_size == info["bytes"]}
            if not rec["same_file_identity_and_size"]:
                raise ValueError(f"protected identity changed: {path}")
        assets[key] = rec
    old_csr = read(OLD / "csr_check.json")["snapshot_hashes"]
    for name, record in old_csr.items():
        for location, root in (("runtime", DATA), ("snapshot", snapshot)):
            path = root / "normalized" / name
            observed = sha(path)
            match = observed == record[location]["sha256"]
            assets[str(path)] = {"sha256": observed, "historical_sha256_match": match}
            if not match:
                raise ValueError(f"normalized protected file checksum changed: {path}")
    trees = {}
    for label, root in (("main", MAIN), ("runtime", RUNTIME), ("upstream", upstream)):
        before = RUN / f"{label}-before.txt"
        before_text = before.read_text(encoding="utf-8").strip() if before.exists() else ""
        status = git(root, "status", "--porcelain=v1", "--untracked-files=all", "--", ".",
                     ":(exclude)diagnostics/2026-11-30-column-replay")
        trees[label] = {"head": git(root, "rev-parse", "HEAD"), "matches_before": before_text == status,
                        "status_count": len(status.splitlines())}
        if not trees[label]["matches_before"]:
            raise ValueError(f"workspace status changed outside the isolated run: {root}")
    source_hashes = {}
    for path in (RUNTIME / "doom/engine.py", RUNTIME / "doom/game.py", RUNTIME / "doom/prepare.py",
                 *(MAIN / "code/live" / f for f in ("loop.py", "brain.py", "retina.py",
                   "discover_readout.py", "readout.py", "visual_control.py"))):
        value = sha(path)
        source_hashes[str(path)] = {"sha256": value,
            "historical_match": value == base["source_and_evidence_sha256"][str(path)]}
    resources = {}
    statuses = {}
    for label in ("oracle", "factorial", "factorial_short", "mapping", "replay"):
        gate_path, trace = RUN / f"{label}_gate.json", RUN / f"{label}_resource_trace.json"
        if gate_path.exists() and trace.exists():
            g, m = read(gate_path), read(trace)
            resources[label] = {"allowed": g["allowed"], "stop_requested": m["stop_requested"],
                                **{k: m[k] for k in ("started_at_utc", "finished_at_utc",
                "peak_tree_rss_bytes", "peak_tree_private_commit_bytes", "min_ram_available_bytes",
                "min_commit_available_bytes", "sample_count")}}
    for label, file in (("oracle", "oracle_regression.json"), ("factorial_short", "factorial_summary.json"),
                        ("mapping", "column_mapping.json"), ("replay_technical", "replay_summary.json")):
        path = RUN / file
        statuses[label] = read(path)["status"] if path.exists() else "UNVERIFIED"
    statuses["factorial_first"] = "FAILED (360 s wall timer)"
    statuses["production_change"] = "isolated copies only"
    bundle = {}
    for file in RUN.rglob("*"):
        if file.is_file() and file.name != "manifest.json":
            bundle[str(file.relative_to(RUN))] = sha(file)
    write_json(RUN / "manifest.json",
       {"run_id": RUN.name, "parent_run": str(OLD), "parent_manifest_sha256": sha(OLD / "baseline_manifest.json"),
        "parent_artifact_count": len(base["diagnostic_artifact_sha256"]), "protected_data": assets,
        "worktrees": trees, "source_hashes": source_hashes, "statuses": statuses, "resources": resources, "config": CONFIG,
        "clock_timezone": "Asia/Shanghai", "platform": platform.platform(), "python": sys.version,
        "dependencies": {k: version(k) for k in ("numpy", "numba", "brian2", "vizdoom", "pyarrow")},
        "wall_scope": "same inherited resource guard; distinct explicit wall caps per diagnostic job",
        "reporting_unit": "Micrograph or paired bilateral column, two spatial blocks at holdout",
        "replay_interpretation": "Comparable offered background; accepted load depends on refractory state",
        "artifacts_sha256": bundle})
    print("Sealed", len(bundle), "diagnostic artifacts")


if __name__ == "__main__":
    main()


