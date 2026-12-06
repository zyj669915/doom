"""Audit completed/partial captures and export a 1 ms trace without model steps."""
import csv
import math
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
import numpy as np

from continuation_inputs import read
from descriptive_replay import make_descriptives, write_descriptives
from prepare_copies import CONFIG, write_json

RAW = RUN / "replay_raw"
DT = CONFIG["dt_ms"]
STEPS = round(CONFIG["frame_ms"] / DT) * CONFIG["measurement_frames"]
PER_FRAME = round(CONFIG["frame_ms"] / DT)
DELAY_STEPS = round(1.8 / DT)
STRIDE = round(1 / DT)
MOTION = ("right_0", "right_8", "left_0", "left_8")
TECH = read(RUN / "replay_summary.json") if (RUN / "replay_summary.json").is_file() else {}


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def cyclic_intervals(ticks, length):
    if not len(ticks):
        return np.empty(0, dtype=int)
    return np.sort(np.diff(np.r_[ticks, ticks[0] + length]))


def transform_audit(events, offsets, w, raw_replays):
    n = len(events)
    original_indices = [np.flatnonzero(column) for column in events.T]
    reverse = events[::-1]
    shuffle = np.column_stack([np.roll(x, int(offset)) for x, offset in zip(events.T, offsets)])
    reverse_indices = [np.flatnonzero(column) for column in reverse.T]
    shuffle_indices = [np.flatnonzero(column) for column in shuffle.T]
    counts = events.sum(axis=0, dtype=np.int64)
    assert np.array_equal(reverse.sum(axis=0, dtype=np.int64), counts)
    assert np.array_equal(shuffle.sum(axis=0, dtype=np.int64), counts)
    assert all(np.array_equal(np.diff(o)[::-1], np.diff(b)) for o, b in zip(original_indices, reverse_indices))
    assert all(np.array_equal(cyclic_intervals(o, n), cyclic_intervals(c, n))
               for o, c in zip(original_indices, shuffle_indices))
    wrap = sum(int(np.count_nonzero(o + off >= n)) for o, off in zip(original_indices, offsets))
    transformed = {"A": events, "B": reverse, "C": shuffle}
    for name, dat in raw_replays.items():
        this = transformed[name].astype(np.float64)
        assert np.allclose(this @ np.maximum(w, 0), dat["path_offered_e"], rtol=0, atol=1e-8)
        assert np.allclose(this @ np.maximum(-w, 0), dat["path_offered_i"], rtol=0, atol=1e-8)
        assert len(dat["state"]) == n
    if sorted(raw_replays) == list("ABC"):
        take = ["offered_target_edge_events", "path_offered_e", "path_offered_i"]
        for key in take:
            ref = raw_replays["A"][key].sum(axis=0) if key != take[0] else raw_replays["A"][key]
            for m in ("B", "C"):
                raw = raw_replays[m][key]
                val = raw.sum(axis=0) if key != take[0] else raw
                assert np.allclose(ref, val, rtol=0, atol=1e-8)
    return {"steps": n, "l1_source_events": int(counts.sum()), "source_count": len(counts),
            "replay_modes_verified": sorted(raw_replays), "circular_wrap_events": wrap,
            "left_boundary_ticks": DELAY_STEPS,
            "boundary_arrivals_in_first_delay_ms": {k: int(a[:DELAY_STEPS].sum()) for k, a in transformed.items()},
            "boundary_arrivals_in_last_delay_ms": {k: int(a[-DELAY_STEPS:].sum()) for k, a in transformed.items()},
            "intervals_reverse_and_cyclic_shuffle_preserved": True}


def trace_features(capture, observed, condition, label, meta):
    size = len(capture["state"])
    starts = np.arange(0, size, STRIDE)
    ends = np.minimum(starts + STRIDE, size)
    if observed is None:
        vn = capture["state"][:, :, 0]
        gn = capture["state"][:, :, 1]
        ref = capture["discrete"][:, :, 0]
        spikes = capture["discrete"][:, :, 1]
        ex = inh = pe = pi = None
    else:
        vn, gn, ex, inh = np.moveaxis(observed["state"], -1, 0)
        ref, spikes = np.moveaxis(observed["discrete"], -1, 0)
        pe, pi = observed["path_offered_e"], observed["path_offered_i"]
    natural = capture["state"][:, :, 0]
    bg_e, bg_i = np.moveaxis(capture["background"], -1, 0)
    s = np.add.reduceat(spikes, starts, axis=0)
    all_sums = [np.add.reduceat(a, starts, axis=0) if a is not None else None
                for a in (bg_e, bg_i, pe, pi, ex, inh)]
    for k, (start, end) in enumerate(zip(starts, ends)):
        frame = (end - 1) // PER_FRAME
        for j, col in enumerate(meta):
            yield (condition, label, col["split"], col["pair"], col["eye"], col["target_type"],
                   col["cell_id"], start, end, f"{start * DT:.1f}", f"{end * DT:.1f}",
                   *(f"{a[end-1,j]:.8g}" for a in (vn, gn, natural)), ref[end-1,j], s[k,j],
                   f"{capture['optical'][frame,col['column']]:.7g}",
                   *(f"{a[k,j]:.8g}" if a is not None else "" for a in all_sums))


def optional_fallback(captures, status):
    if (RUN/"replay_results.csv").is_file():
        return
    with (RUN / "replay_results.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "stimulus", "status", "captured_ticks", "note"])
        for stimulus in MOTION:
            c = captures.get(stimulus, {})
            for condition in "ABC":
                if condition in c.get("modes", []):
                    note = "available descriptive trace; science gate not passed"
                else:
                    note = "condition not completed"
                writer.writerow([condition, stimulus, status, c.get("ticks", 0), note])


def main():
    state = read(RUN / "replay_process_status.json") if (RUN / "replay_process_status.json").is_file() else {}
    exit_code = (RUN / "replay_exit_code.txt").read_text(encoding="utf-8").strip()
    monitor = state.get("monitor", {})
    process_ok = exit_code == "0" and state.get("routine_exit_code") == 0 and not monitor.get("stop_requested", True)
    completed = {}
    features = {}
    fields = ("condition", "stimulus", "split", "pair", "eye", "target_type", "body_id",
              "bin_start_tick", "bin_stop_exclusive_tick", "bin_start_ms", "bin_stop_ms",
              "v_end_mv", "g_end_mv", "natural_capture_v_end_mv", "refractory_end_ticks", "spikes_in_bin",
              "local_optical_response", "background_offered_e_sum_mv_eq", "background_offered_i_sum_mv_eq",
              "l1_offered_e_sum_mv_eq", "l1_offered_i_sum_mv_eq", "accepted_e_sum_mv_eq", "accepted_i_sum_mv_eq")
    trace_rows = 0
    with (RUN / "replay_trace.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        layout_file = RAW / "input_layout.npz"
        if layout_file.is_file():
            layout = arrays(layout_file)
            meta = read(RAW / "columns.json")["targets"]
            for stimulus in ("static_gray", *MOTION):
                cfile, partial = (RAW / f"{stimulus}_{tag}.npz" for tag in ("capture", "partial"))
                rawfile = cfile if cfile.is_file() else partial
                if not rawfile.is_file():
                    continue
                capture = arrays(rawfile)
                choices = "D" if stimulus == "static_gray" else "ABC"
                replays = {m: arrays(p) for m in choices if (p := RAW / f"{stimulus}_{m}_replay.npz").is_file()}
                n = len(capture["state"])
                completed[stimulus] = {"ticks": n, "modes": sorted(replays), "complete_raw_capture": n == STEPS}
                if stimulus != "static_gray" and n == STEPS:
                    completed[stimulus]["transform_audit"] = transform_audit(
                        capture["l1"], layout["shuffle_ticks"], layout["weights_mv"], replays)
                for mode, observed in (replays or {"capture": None}).items():
                    trace = trace_features(capture, observed, mode, stimulus, meta)
                    for row in trace:
                        writer.writerow(row)
                        trace_rows += 1
                features[stimulus] = {m: {typ: {
                    "n_spikes": int(w["discrete"][:, indices, 1].sum()),
                    "accepted_e_sum_mv_eq": float(w["state"][:, indices, 2].sum(dtype=np.float64)),
                    "accepted_i_sum_mv_eq": float(w["state"][:, indices, 3].sum(dtype=np.float64))}
                    for typ in ("mi1", "tm3")
                    for indices in [[i for i, m in enumerate(meta) if m["target_type"] == typ]]}
                    for m, w in replays.items()}
    full_motion = sum(completed.get(s, {}).get("complete_raw_capture", False) for s in MOTION)
    complete_modes = sum(len(completed.get(s, {}).get("modes", [])) for s in MOTION)
    if process_ok:
        assert TECH["status"] == "PASS" and full_motion == 4 and complete_modes == 12
        assert all(TECH["natural_comparisons"][s]["pass"] for s in ("static_gray", *MOTION))
        assert TECH["positive_control"]["status"] == "PASS"
        assert TECH["eligible_motion_holdout_pairs"] == {"mi1": [4,5,6,7], "tm3": [4,5,6,7]}
        status = "VERIFIED"
    else:
        status = "UNVERIFIED"
    descriptions = []
    if not process_ok and (RAW / "input_layout.npz").is_file():
        descriptions = make_descriptives(RAW, MOTION)
        write_descriptives(RUN / "replay_results.csv", descriptions)
    optional_fallback(completed, status)
    coverage = []
    if descriptions:
        for row in descriptions:
            if row["condition"] == "A" and row["split"] == "heldout":
                coverage.append({k: row[k] for k in ("stimulus", "target_type", "pair", "eye", "cell_id", "hex_1",
                     "hex_2", "l1_edge_events", "matched_l1_source_idx", "matched_l1_source_event_count",
                     "r1_spikes", "spikes", "uncalibrated_v_harmonic_mv", "uncalibrated_v_vs_optical_phase_deg")})
    phase = {}
    results = RUN / "replay_results.csv"
    with results.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if process_ok:
        assert len(rows) == 512
        for t in ("mi1", "tm3"):
            selected = [r for r in rows if r["split"] == "heldout" and r["target_type"] == t]
            phase[t] = {mode: {
                "n_rows": len(x),
                "median_v_projection_mv": float(np.median([float(r["v_projection_mv"]) for r in x])),
                "median_v_harmonic_mv": float(np.median([float(r["v_harmonic_mv"]) for r in x])),
                "median_neighbor_phase_error_deg": float(np.median([float(r["neighbor_phase_error_deg"]) for r in x])),
                "median_first_l1_arrival_ms": float(np.median([float(r["first_l1_arrival_ms"]) for r in x
                                                               if r["first_l1_arrival_ms"] != ""]))
                    if any(r["first_l1_arrival_ms"] != "" for r in x) else None,
                "median_first_v_deviation_ms": float(np.median([float(r["first_v_deviation_0p05_ms"]) for r in x
                                                                 if r["first_v_deviation_0p05_ms"] != ""]))
                    if any(r["first_v_deviation_0p05_ms"] != "" for r in x) else None,
                "spikes": sum(int(r["spikes"]) for r in x),
                "accepted_e_sum_mv_eq": sum(float(r["accepted_e_mv_eq"]) for r in x),
                "accepted_i_sum_mv_eq": sum(float(r["accepted_i_mv_eq"]) for r in x)}
                for mode in ("A", "B", "C", "D") for x in [[r for r in selected if r["condition"] == mode]]}
    write_json(RUN / "replay_audit.json", {"technical_status": status, "complete_motion_inputs": full_motion,
        "complete_motion_replays": complete_modes, "trace_rows": trace_rows, "source_dt_ms": DT,
        "export_bin_ms": STRIDE*DT, "captures": completed, "features": features, "heldout_descriptive": phase, "coverage_evidence": coverage})
    print("Verified exported input windows:", full_motion, "A/B/C windows:", complete_modes,
          "trace rows:", trace_rows, "technical status:", status)


if __name__ == "__main__":
    main()

