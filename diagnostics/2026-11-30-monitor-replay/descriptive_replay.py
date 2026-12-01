"""Descriptive measurements for retained traces when the scientific gate withholds scoring."""
import csv
import json
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
import numpy as np
from prepare_copies import CONFIG

DT = CONFIG["dt_ms"]
FRAME_TICKS = round(CONFIG["frame_ms"] / DT)


def harmonic(samples, freq=2.5):
    t = (np.arange(len(samples)) + .5) * DT / 1000
    return 2 / len(t) * (np.exp(-2j * np.pi * freq * t) @ samples)


def unpack(path):
    with np.load(path, allow_pickle=False) as stream:
        return {name: stream[name] for name in stream.files}


def row_summaries(capture, replay, reference, layout, columns, mode, condition):
    if replay is None:
        return
    filt = np.repeat(capture["optical"], FRAME_TICKS, axis=0)
    v, g, e, inh = np.moveaxis(replay["state"], -1, 0)
    idx = [t["column"] for t in columns["targets"]]
    v_wave = harmonic(v)
    local = harmonic(filt) if len(filt) == len(v) else None
    w = layout["weights_mv"]
    sources = layout["l1_graph_indices"]
    source_counts = capture["l1"].sum(axis=0, dtype=np.int64)
    for j, info in enumerate(columns["targets"]):
        col = columns["columns"][idx[j]]
        events = replay["path_offered_e"][:, j] + replay["path_offered_i"][:, j]
        at = np.flatnonzero(events)
        firings = np.flatnonzero(replay["discrete"][:, j, 1])
        ref_v = reference[:, j] if reference is not None and len(reference) == len(v) else None
        dev = v[:, j] - ref_v if ref_v is not None and mode != "D" else None
        deviations = np.flatnonzero(np.abs(dev) >= .05) if dev is not None else []
        h_val = local[idx[j]] if local is not None else 0
        peer = next(k for k, target in enumerate(columns["targets"])
                    if target["target_type"] == info["target_type"] and target["eye"] == info["eye"]
                    and target["block"] == info["block"] and target["column"] != info["column"])
        neighbor = (v_wave[j] * np.conj(v_wave[peer]) * np.conj(h_val) * local[idx[peer]]) if local is not None else 0
        event_sources = [int(x) for x in sources[(w[:, j] != 0) & (source_counts > 0)]]
        source_main = next((int(k) for k, i in enumerate(sources) if i == col["l1"]), None)
        yield {"condition": mode, "stimulus": condition,
               "status": "VERIFIED" if mode == "D" else "UNVERIFIED",
               "analysis_scope": "descriptive; calibrated scientific score withheld",
               **info, "hex_1": col["hex"][0], "hex_2": col["hex"][1],
               "r1_spikes": int(capture["r1_spikes"][:, idx[j]].sum()),
               "matched_l1_source_idx": col["l1"],
               "matched_l1_source_event_count": int(source_counts[source_main]) if source_main is not None else "",
               "l1_edge_events": int(replay["offered_target_edge_events"][j]),
               "firing_l1_source_indices": ";".join(map(str, event_sources)),
               "first_l1_arrival_ms": int(at[0]) * DT if len(at) else "",
               "l1_offered_e_mv_eq": float(replay["path_offered_e"][:, j].sum()),
               "l1_offered_i_mv_eq": float(replay["path_offered_i"][:, j].sum()),
               "accepted_e_mv_eq": float(e[:, j].sum(dtype=np.float64)),
               "accepted_i_mv_eq": float(inh[:, j].sum(dtype=np.float64)),
               "v_mean_mv": float(v[:, j].mean()),
               "v_peak_to_peak_mv": float(np.ptp(v[:, j])),
               "g_mean_mv": float(g[:, j].mean()),
               "uncalibrated_v_harmonic_mv": float(abs(v_wave[j])) if mode != "D" else "",
               "local_optical_harmonic": float(abs(h_val)) if mode != "D" else "",
               "uncalibrated_v_vs_optical_phase_deg": float(np.angle(v_wave[j] * np.conj(h_val), deg=True))
                   if abs(h_val) > 1e-8 and abs(v_wave[j]) > 1e-8 and mode != "D" else "",
               "uncalibrated_relative_neighbor_phase_residual_deg": float(np.angle(neighbor, deg=True))
                   if abs(neighbor) > 1e-15 and mode != "D" else "",
               "first_v_deviation_from_static_0p05_mv_ms": int(deviations[0]) * DT if len(deviations) else "",
               "first_v_deviation_polarity": int(np.sign(dev[deviations[0]])) if len(deviations) else "",
               "spikes": len(firings), "first_spike_ms": int(firings[0]) * DT if len(firings) else ""}


def make_descriptives(raw, motions):
    layout = unpack(raw / "input_layout.npz")
    cols = json.loads((raw / "columns.json").read_text(encoding="utf-8"))
    s = raw / "static_gray_D_replay.npz"
    ref = unpack(s)["state"][:, :, 0] if s.exists() else None
    results = []
    for stimulus in ("static_gray", *motions):
        path = raw / f"{stimulus}_capture.npz"
        if not path.exists():
            continue
        capture = unpack(path)
        for mode in ("D" if stimulus == "static_gray" else "ABC"):
            result = raw / f"{stimulus}_{mode}_replay.npz"
            if result.exists():
                results.extend(row_summaries(capture, unpack(result), ref, layout, cols, mode, stimulus))
    return results


def write_descriptives(path, rows):
    if not rows:
        return False
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return True
