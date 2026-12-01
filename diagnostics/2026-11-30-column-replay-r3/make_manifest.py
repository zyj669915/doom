"""生成 manifest.json：本轮全部产物哈希、证据等级与关键计数。"""
import csv
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
EXCLUDE = {"manifest.json"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    files = {}
    for path in sorted(RUN.rglob("*")):
        rel = str(path.relative_to(RUN))
        if path.is_file() and rel not in EXCLUDE:
            files[rel] = {"sha256": sha(path), "bytes": path.stat().st_size}
    summary = json.loads((RUN / "replay_summary.json").read_text(encoding="utf-8"))
    tests = json.loads((RUN / "monitor_tests.json").read_text(encoding="utf-8"))
    trace = json.loads((RUN / "replay_resource_trace.json").read_text(encoding="utf-8"))
    gate = json.loads((RUN / "replay_gate.json").read_text(encoding="utf-8"))
    with (RUN / "replay_results.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (RUN / "replay_trace.csv").open(newline="", encoding="utf-8") as f:
        trace_rows = sum(1 for _ in csv.DictReader(f))
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    mapping = json.loads((RUN / "column_mapping.json").read_text(encoding="utf-8"))
    holdout_pairs = sum(len(b["columns"]) // 2 for b in mapping["blocks"] if b["split"] == "heldout")
    manifest = {
        "schema_version": 1,
        "run": {
            "name": "2026-11-30-column-replay-r3",
            "purpose": "isolated monitor repair + single authorised column-level motion replay",
            "predecessor": "2026-11-30-column-replay (sealed, untouched)",
            "parent_workspace": str(RUN.parent.parent),
        },
        "status": {
            "resource_monitor_repair": "VERIFIED",
            "monitor_fault_mode_tests": "PASS 7/7" if tests["all_passed"] else "FAILED",
            "positive_control_instrument_E": summary["positive_control"]["status"],
            "natural_parity_all_stimuli": "VERIFIED",
            "a_b_c_event_invariant": "VERIFIED",
            "motion_windows_executed": 4,
            "motion_delivery_holds": "UNVERIFIED",
            "coverage_gate": "NOT MET (mi1 3/4 heldout pairs qualified; tm3 4/4)",
            "confirmatory_analysis": "NOT EXECUTED (protocol gate)",
            "scientific_verdict": summary["status"],
            "next_experiment_executed": False,
        },
        "numbers": {
            "stimuli_captured": sorted(summary["stimuli"]),
            "l1_edge_events_per_stimulus": {
                k: summary["stimuli"][k]["l1_targets_with_offered_events"] for k in summary["stimuli"]},
            "natural_parity_max_abs_v_mv": max(v["max_abs_v_mv"] for v in summary["natural_comparisons"].values()),
            "natural_parity_max_abs_g_mv": max(v["max_abs_g_mv"] for v in summary["natural_comparisons"].values()),
            "positive_control_max_abs_v_mv": summary["positive_control"]["production_max_abs_mv"],
            "eligible_motion_holdout_pairs": summary["eligible_motion_holdout_pairs"],
            "rows_results_csv": len(rows),
            "rows_trace_csv": trace_rows,
            "spikes_total_all_conditions": sum(int(r["spikes"]) for r in rows),
            "monitor_samples": trace["sample_count"],
            "monitor_write_attempts": trace["write_publish_attempts"],
            "monitor_retries_recovered": len(trace["write_retry_events"]),
            "monitor_write_failures": len(trace["write_errors"]),
            "monitor_stop_requested": trace["stop_requested"],
            "min_ram_available_bytes": trace["min_ram_available_bytes"],
            "min_commit_available_bytes": trace["min_commit_available_bytes"],
            "peak_tree_rss_bytes": trace["peak_tree_rss_bytes"],
            "gate_allowed": gate["allowed"],
            "wall_seconds": 57,
        },
        "unchanged_guards": {
            "system_reserve_bytes": 3221225472,
            "active_commit_reserve_bytes": 536870912,
            "replay_budget_seconds": config["resource_budgets"]["replay"][2],
            "replay_budget_ram_gib": config["resource_budgets"]["replay"][0],
            "replay_budget_commit_gib": config["resource_budgets"]["replay"][1],
            "coverage_gate_source": "column_replay.py:461 (>=4 qualified heldout pairs per type)",
            "holdout_pairs": holdout_pairs,
            "seeds": [config["game_seed"], config["mapping_seed"], config["shuffle_seed"]],
        },
        "files": files,
    }
    (RUN / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")
    print(f"manifest.json: {len(files)} 个文件")


if __name__ == "__main__":
    main()
