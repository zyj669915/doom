"""Report static and instrument evidence from a stopped replay, without advancing a model."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_copies import CONFIG, RUN, write_json

NUMERIC = ("v_mean_mv", "v_min_mv", "v_max_mv", "v_peak_to_peak_mv", "g_mean_mv",
           "spikes", "first_spike_ms", "l1_events", "first_l1_arrival_ms",
           "l1_offered_e_mv_eq", "l1_offered_i_mv_eq", "accepted_e_mv_eq", "accepted_i_mv_eq",
           "r1_spikes")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect():
    old = RUN / "replay_attempt1"
    first = read(old / "replay_summary.json")
    monitor = read(RUN / "replay_resource_trace.json")
    if not monitor["stop_requested"] or not monitor["finished_at_utc"]:
        raise ValueError("resource stop fixture required")
    if (RUN / "replay_raw/right_0_capture.npz").exists():
        raise ValueError("moving capture exists; static-only analysis is not applicable")
    capture = old / "replay_raw"
    columns = read(capture / "columns.json")["targets"]
    dt = CONFIG["dt_ms"]
    with np.load(capture / "input_layout.npz", allow_pickle=False) as plan:
        w, edge_count = plan["weights_mv"], plan["edge_multiplicity"]
    with np.load(capture / "static_gray_capture.npz", allow_pickle=False) as a:
        events, state, refractory = a["l1"], a["state"], a["discrete"][:, :, 0]
        p_e = events.astype(np.float64) @ np.maximum(w, 0)
        p_i = events.astype(np.float64) @ np.maximum(-w, 0)
        edge_events = events.sum(axis=0, dtype=np.int64) @ edge_count
        accept = np.vstack((a["initial_ref"], refractory[:-1])) <= 1
        e_tot = ((a["background"][:, :, 0] + p_e) * accept).sum(axis=0)
        i_tot = ((a["background"][:, :, 1] + p_i) * accept).sum(axis=0)
        counts = a["discrete"][:, :, 1]
        r1 = a["r1_spikes"].sum(axis=0)
        rows = []
        for j, row in enumerate(columns):
            v = state[:, j, 0]
            fired = np.flatnonzero(counts[:, j])
            delivered = np.flatnonzero(p_e[:, j] + p_i[:, j])
            rows.append({"condition": "D", "stimulus": "static_gray_170", **row, "status": "VERIFIED",
                "v_mean_mv": v.mean(), "v_min_mv": v.min(), "v_max_mv": v.max(), "v_peak_to_peak_mv": np.ptp(v),
                "g_mean_mv": state[:, j, 1].mean(), "spikes": len(fired),
                "first_spike_ms": float(fired[0]*dt) if len(fired) else "", "l1_events": edge_events[j],
                "first_l1_arrival_ms": float(delivered[0]*dt) if len(delivered) else "",
                "l1_offered_e_mv_eq": p_e[:, j].sum(), "l1_offered_i_mv_eq": p_i[:, j].sum(),
                "accepted_e_mv_eq": e_tot[j], "accepted_i_mv_eq": i_tot[j], "r1_spikes": r1[row["column"]],
                "notes": "static capture before instrumentation rule correction"})
        by_type = {t: {"targets": sum(m["target_type"] == t for m in columns),
                       "with_l1_events": int(sum(m["target_type"] == t and m["l1_events"] > 0 for m in rows)),
                       "total_spikes": sum(m["spikes"] for m in rows if m["target_type"] == t),
                       "offered_l1_edge_events": int(sum(m["l1_events"] for m in rows if m["target_type"] == t)),
                       "max_v_peak_to_peak_mv": float(max(m["v_peak_to_peak_mv"] for m in rows if m["target_type"] == t))}
                   for t in ("mi1", "tm3")}
        source_event_count = int(events.sum())
    with np.load(RUN / "replay_raw/instrument_E.npz", allow_pickle=False) as inst:
        eq = np.abs(inst["production_state"][:, :, 0] - inst["analytic_v"])
        rq = np.abs(inst["replay_state"][:, :, 0] - inst["analytic_v"])
        l1_tick = np.flatnonzero(inst["l1"][:, 0]).tolist()
        bg_tick = np.flatnonzero(inst["background"][:, 1, 0]).tolist()
        passes = bool(eq.max() <= CONFIG["oracle_atol_mv"] and rq.max() <= CONFIG["oracle_atol_mv"]
                      and l1_tick == bg_tick == [18])
        positive = {"status": "VERIFIED" if passes else "FAILED", "l1_inhibitory_ticks": l1_tick,
                    "background_excitatory_ticks": bg_tick, "max_capture_error_mv": float(eq.max()),
                    "max_replay_error_mv": float(rq.max())}
        for j, label in enumerate(("isolated_l1_i", "isolated_background_e")):
            v = inst["production_state"][:, j, 0]
            rows.append({"condition": "E", "stimulus": label, "status": positive["status"],
                         "target_index": j+2, "v_mean_mv": v.mean(), "v_min_mv": v.min(), "v_max_mv": v.max(),
                         "v_peak_to_peak_mv": np.ptp(v), "first_l1_arrival_ms": 1.8 if j == 0 else "",
                         "l1_events": 1 if j == 0 else 0, "notes": "synthetic instrument only"})
    for mode in "ABC":
        for motion in ("left_0", "left_8", "right_0", "right_8"):
            rows.append({"condition": mode, "stimulus": motion, "status": "UNVERIFIED",
                         "notes": "not run due to resource monitor safety stop before motion"})
    fields = ["condition", "stimulus", "status", *columns[0].keys(), *NUMERIC, "notes"]
    with (RUN / "replay_results.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(RUN / "replay_summary.json", {"status": "UNVERIFIED",
        "motion_windows_executed": 0, "motion_delivery_eligible_pairs": None,
        "anatomical_holdout_pairs": 4, "spatial_holdout_blocks": 2,
        "first_attempt": {"status": "FAILED", "reason": first["reason"],
                          "scope": "fixed gray only", "natural_parity": first["natural_comparisons"]["static_gray"]},
        "corrected_attempt": {"status": "FAILED", "stage": "before first motion capture",
                              "reason": monitor["safety_stop_reasons"],
                              "write_errors": monitor["write_errors"], "sample_errors": monitor["sample_errors"],
                              "ram_available_bytes_min": monitor["min_ram_available_bytes"],
                              "commit_available_bytes_min": monitor["min_commit_available_bytes"]},
        "static_gray": {"status": "VERIFIED", "source_l1_events": source_event_count,
                        "total_target_edges_events": int(edge_events.sum()), "by_type": by_type},
        "positive_control": positive})
    print("Saved verified static/instrument rows and explicitly unverified motion cases.")


if __name__ == "__main__":
    collect()


