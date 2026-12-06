"""Summarize raw traces and write a reproducibility manifest for this run."""
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from collections import defaultdict

RUN = Path(__file__).resolve().parent
MAIN = Path(r"D:\doom")
RUNTIME = Path(r"D:\fly\doomfly")
UPSTREAM = Path(r"D:\doomfly")
ARCHIVE = MAIN / "00_archive/2026-11-24"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def write(name, data):
    with (RUN / name).open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def grouped_replay():
    groups = defaultdict(list)
    with (RUN / "propagation.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            groups[row["run"], row["layer"]].append(row)
    summary = defaultdict(dict)
    for (label, layer), rows in groups.items():
        latency = [float(r["first_spike_ms_from_probe"]) for r in rows if r["first_spike_ms_from_probe"]]
        summary[label][layer] = {
            "n": int(rows[0]["n"]), "last_active": int(rows[-1]["active_count"]),
            "max_frame_spiking_cells": max(int(r["spiking_count"]) for r in rows),
            "total_spikes": sum(int(r["spikes"]) for r in rows),
            "mean_hz": sum(float(r["mean_hz"]) for r in rows) / len(rows),
            "max_sampled_v_mv": max(float(r["v_max_mv"]) for r in rows),
            "mean_v_mv": sum(float(r["v_mean_mv"]) for r in rows) / len(rows),
            "mean_net_g_mv": sum(float(r["net_g_mean_mv"]) for r in rows) / len(rows),
            "max_drive_mv_equiv": max(float(r["drive_max_eq_mv"]) for r in rows),
            "accepted_e_sum_mv_equiv": sum(float(r["accepted_e_sum_eq_mv"]) for r in rows),
            "accepted_i_abs_sum_mv_equiv": sum(float(r["accepted_i_abs_sum_eq_mv"]) for r in rows),
            "first_spike_ms_from_probe": min(latency) if latency else None,
            "pulse_window_spikes": int(rows[0]["spikes"]),
            "pulse_window_e_mv_equiv": float(rows[0]["accepted_e_sum_eq_mv"]),
            "pulse_window_i_abs_mv_equiv": float(rows[0]["accepted_i_abs_sum_eq_mv"]),
        }
    return summary


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True, encoding="utf-8").strip()


def manifest():
    asset = read("asset_audit.json")
    solver = read("solver_summary.json")
    replay = read("propagation_summary.json")
    csr = read("csr_check.json")
    roots = {"main": MAIN, "runtime": RUNTIME, "upstream": UPSTREAM}
    git_info = {}
    for label, root in roots.items():
        status = git(root, "status", "--porcelain=v1", "--untracked-files=all",
                     "--", ".", ":(exclude)diagnostics")
        status_file = RUN / f"{label}-status.txt"
        baseline = status_file.read_text(encoding="utf-8-sig").strip() if status_file.exists() else ""
        git_info[label] = {"root": str(root), "head": git(root, "rev-parse", "HEAD"),
                           "status_counts": {s: sum(line[:2].strip() == s for line in status.splitlines())
                                             for s in ("M", "D", "??")},
                           "status_unchanged_outside_diagnostics": status == baseline,
                           "status_file": status_file.name if status_file.exists() else None}
    primary = [
        *sorted((MAIN / "code/live").glob("*.py")), *(MAIN / "docs").glob("*.md"),
        ARCHIVE / "legacy_root/AGENTS.md", ARCHIVE / "legacy_root/program.md",
        *(p for p in ARCHIVE.iterdir() if p.suffix in (".md", ".json", ".csv", ".npz")),
        *(RUNTIME / p for p in ("AGENTS.md", "doom/engine.py", "doom/kernel.cpp", "doom/native.py",
           "doom/prepare.py", "doom/game.py", "doom/transmitters.py", "tests/test_doom_reference.py")),
        *(UPSTREAM / p for p in ("AGENTS.md", "doom/engine.py", "doom/kernel.cpp", "doom/native.py",
           "doom/prepare.py", "doom/game.py", "doom/transmitters.py",
           "docs/doom-neuroscience-review.md", "outputs/doom/audit/data-integrity.json")),
    ]
    probes = {}
    for job in ("solver", "assets", "smoke", "replay", "csr", "crossmatch"):
        gate = read(f"{job}_gate.json")
        mon = read(f"{job}_resource_trace.json")
        probes[job] = {
            "allowed": gate["allowed"], "stop_requested": mon["stop_requested"],
            "started_utc": mon["started_at_utc"], "finished_utc": mon["finished_at_utc"],
            "ram_budget_bytes": gate["need_ram_bytes"], "commit_budget_bytes": gate["need_commit_bytes"],
            "ram_reserve_bytes": gate["reserve_ram_bytes"], "commit_reserve_bytes": gate["reserve_commit_bytes"],
            **{k: mon[k] for k in ("peak_tree_rss_bytes", "peak_tree_private_commit_bytes",
               "min_ram_available_bytes", "min_commit_available_bytes", "sample_count")},
        }
    current_protected = {}
    for name, entry in asset["runtime_hashes"].items():
        path = Path(name)
        if "sha256" in entry and path.name in ("graph.npz", "manifest.json", "source.lock.json"):
            observed = digest(path)
            current_protected[name] = {"sha256": observed, "matches_phase_a": observed == entry["sha256"]}
    return {
        "run_id": RUN.name, "execution_host": platform.platform(), "python": sys.version,
        "executable": sys.executable, "dependencies": {k: version(k) for k in
            ("numpy", "numba", "llvmlite", "brian2", "vizdoom", "pandas", "pyarrow", "scipy")},
        "seed_smoke": 41027, "seed_replay": 41073, "solver_random_seeds": [41073, 41083, 41093, 41103],
        "backend": "production Numba advance, Brian2 independent full reference in B, diagnostic wrapper in C",
        "dt_ms_production": 0.1, "solver_dt_ms": [0.1, 0.05],
        "status": {"phase_a_inventory_smoke": "PASS", "solver_original_A": solver["status_A"],
                   "solver_adapter_B": solver["status_B"], "phase_c_run": replay["status"],
                   "phase_c_directional_validation": "INCONCLUSIVE", "phase_d_current_CSR": csr["status"],
                   "historical_causal_localization": "INVALID", "history_caps_reproduced": "PASS"},
        "clock": {"smoke_game_ticrate_hz": 35, "action_repeat_tics": 1,
                  "smoke_requested_neural_ms_per_tic": 10000 / 35,
                  "smoke_actual_neural_ms_per_tic": 285.7, "replay_frame_ms": 100.0},
        "stop": {"solver": "fixed cases and split exhausted", "smoke": "2 tics",
                 "replay": "fixed frame and arm limits", "csr": "normalized rows exhausted"},
        "statistical_units": {"solver": "micrograph and stimulus instance", "replay": "input sequence",
                              "historical_survival": "episode at nominally fixed layout/game seed"},
        "splits": {"solver": "fixed development, validation, three heldout instances",
                   "replay": "exploratory validation, held-out not executed", "historical_test": "not used"},
        "git": git_info, "protection_recheck": current_protected, "resources": probes,
        "source_and_evidence_sha256": {str(p): digest(p) for p in primary},
        "diagnostic_artifact_sha256": {str(p.relative_to(RUN)): digest(p) for p in RUN.rglob("*")
                                         if p.is_file() and p.name != "baseline_manifest.json"},
    }


if __name__ == "__main__":
    if not (RUN / "replay_metrics.json").exists():
        write("replay_metrics.json", grouped_replay())
    if "--metrics-only" not in sys.argv:
        write("baseline_manifest.json", manifest())
