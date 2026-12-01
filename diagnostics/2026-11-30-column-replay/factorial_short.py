"""Finish the matched regression at a fixed short prefix after the first wall limit."""
import csv
import json
from collections import defaultdict

import numpy as np

from factorial import MS, N, WARM, black, digest, grating, gray, run_condition
from prepare_copies import CONFIG, load_arm, write_json

MEASURE = 2


def snapshot(brain):
    keys = ("v", "g", "drive", "refractory", "queue", "queue_count", "counts", "luminance",
            "active", "active_flag", "nactive", "stim", "cursor", "total_spikes", "sim_ms")
    return {k: (getattr(brain, k).copy() if isinstance(getattr(brain, k), np.ndarray)
                else getattr(brain, k)) for k in keys}


def replay(brain, retina, gain, state, adapt, frames, arm, label, frame_start, out, check,
           mn9, historical_warm=0):
    for k, value in state.items():
        setattr(brain, k, value.copy() if isinstance(value, np.ndarray) else value)
    retina.adapt[:] = adapt
    rows, raw = [], []
    idx = brain.retina
    mask = brain.superclass == "ol_sensory"
    ever = np.zeros(brain.n, bool)
    for j, frame in enumerate(frames):
        check()
        brain.clear_stim()
        if label == "pulse" and j == 0:
            assert not brain.active_flag[mn9]
            brain.add_stim([mn9], 30)
        response = retina.step(frame)
        spike, _ = brain.step(response, MS, retina_gain_vec=gain)
        assert np.array_equal(brain.drive[idx], gain * brain.luminance)
        measure = j >= historical_warm
        if measure:
            ever |= spike > 0
        state_row = {"response": response.copy(), "drive": brain.drive[idx].copy(), "gain": gain.copy(),
                     "v": brain.v[idx].copy(), "g": brain.g[idx].copy(), "spike": spike[idx].copy(),
                     "active": brain.active_flag[idx].copy()}
        raw.append(state_row)
        counts, drive, v = state_row["spike"], state_row["drive"], state_row["v"]
        rows.append({"arm": arm, "condition": label, "frame": frame_start+j, "measurement": measure,
                     "sim_ms": brain.sim_ms, "frame_ms": MS, "n_retina": len(idx),
                     "gain_min": float(gain.min()), "gain_max": float(gain.max()),
                     "drive_p95": float(np.quantile(drive, .95)), "drive_max": float(drive.max()),
                     "hill_near_upper_fraction": float((response >= .99 / 1.35).mean()),
                     "hill_p95": float(np.quantile(response, .95)), "v_max_mv": float(v.max()),
                     "retina_active": int(brain.active_flag[idx].sum()),
                     "retina_spiking": int((counts > 0).sum()), "retina_spikes": int(counts.sum()),
                     "retina_rate_p95_hz": float(np.quantile(counts, .95)*1000/MS),
                     "retina_near_ceiling_fraction": float((counts * 1000/MS >= 409.09).mean()),
                     "all_spikes": int(spike.sum()), "mn9_index": mn9,
                     "mn9_active": int(brain.active_flag[mn9]), "mn9_spikes": int(spike[mn9]),
                     "mn9_v_mv": float(brain.v[mn9]), "mn9_drive_mv_equiv": float(brain.drive[mn9]),
                     "input_sha256": digest(response),
                     "state_sha256": digest(brain.v, brain.g, brain.drive, brain.refractory, brain.active_flag, spike)})
    with (out / "factorial_raw" / f"{arm}_{label}.npz").open("xb") as f:
        base = raw[0]
        arrays = {k: np.stack([r[k] for r in raw]) for k in base}
        np.savez_compressed(f, **arrays, retina_index=idx, retina_body_id=brain.ids[idx],
                            production_left=retina.left, ever_ol_sensory=np.int32(ever[mask].sum()))
    return rows


def safe_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(out, check):
    started = json.loads((out / "factorial_resource_trace.json").read_text(encoding="utf-8"))
    if not started["finished_at_utc"] or started["stop_requested"]:
        raise RuntimeError("initial attempt not settled or stopped on resource safety")
    log = (out / "factorial.log").read_text(encoding="utf-8", errors="replace")
    if "TimeoutError: factorial exceeded 360 s" not in log:
        raise RuntimeError("short attempt only defined for the first attempt's wall timeout")
    initial = out / "factorial_attempt1_results.csv"
    if not initial.exists():
        old = out / "factorial_results.csv"
        old.replace(initial)
    carried = defaultdict(list)
    for row in safe_csv(initial):
        carried[row["arm"], row["condition"]].append(row)
    extra = out / "factorial_short_raw"
    extra.mkdir(exist_ok=False)
    for name in ("loop_logs", "factorial_raw"):
        (extra / name).mkdir(exist_ok=False)
    dark = black()
    stimuli = {"black": [dark] * N, "gray": [gray(128)] * N, "right": grating(1),
               "left": grating(-1), "pulse": [dark] * N}
    records, all_stats, used = {}, {}, {}
    with (out / "factorial_results.csv").open("x", newline="", encoding="utf-8") as f:
        writer = None

        def save(arm, label, rows, origin):
            nonlocal writer
            rows = [dict(row, attempt=origin) for row in rows if str(row["measurement"]) == "True"]
            records[arm, label] = rows
            used[f"{arm}_{label}"] = origin
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            stats = {"n_frames": len(rows), "total_retina_spikes": sum(int(r["retina_spikes"]) for r in rows),
                     "total_mn9_spikes": sum(int(r["mn9_spikes"]) for r in rows),
                     "max_frame_spiking_retina": max(int(r["retina_spiking"]) for r in rows),
                     "max_retina_rate_p95_hz": max(float(r["retina_rate_p95_hz"]) for r in rows),
                     "max_near_ceiling_fraction": max(float(r["retina_near_ceiling_fraction"]) for r in rows)}
            all_stats[f"{arm}_{label}"] = stats
            print(arm, label, origin, stats, flush=True)

        for arm in CONFIG["arm_fixes"]:
            check()
            module = load_arm(arm, "loop")
            label = "closed_loop"
            native = carried[arm, label]
            if len(native) == 2:
                save(arm, label, native, "attempt1_native")
                gain_source = out / "factorial_raw" / f"{arm}_{label}.npz"
            else:
                rows, _ = run_condition(extra, module, arm, label, None, 0, False, check)
                save(arm, label, rows, "short_native")
                gain_source = extra / "factorial_raw" / f"{arm}_{label}.npz"
            with np.load(gain_source, allow_pickle=False) as z:
                gain, indices = z["gain"][0].copy(), z["retina_index"].copy()
            missing = [k for k in stimuli if len(carried[arm, k]) < WARM + MEASURE]
            needs_archive = arm in ("A", "B") and len(carried[arm, "archive_bright"]) < 14
            if missing or needs_archive:
                brain = module.StimBrain(module.GRAPH)
                retina = module.Retina(brain.uv, mode="lattice")
                assert np.array_equal(indices, brain.retina)
                mn9 = next(r["index"] for r in json.loads(module.MANIFEST.read_text(encoding="utf-8"))["readouts"]
                           if r["type"] == "MN9")
                expected = retina.rgain * (CONFIG["retina_gain"] if arm in ("B", "D") else 1)
                assert np.array_equal(gain, expected)
                if needs_archive:
                    cold, cold_adapt = snapshot(brain), retina.adapt.copy()
                for _ in range(WARM):
                    check()
                    brain.step(retina.step(dark), MS, retina_gain_vec=gain)
                warm, adapted = snapshot(brain), retina.adapt.copy()
            for label, frames in stimuli.items():
                rows = carried[arm, label]
                if len(rows) < WARM + MEASURE:
                    rows = replay(brain, retina, gain, warm, adapted, frames[:MEASURE], arm,
                                  label, WARM, extra, check, mn9)
                    origin = "short_fixed_input"
                else:
                    rows = rows[WARM:WARM+MEASURE]
                    origin = "attempt1_fixed_prefix"
                save(arm, label, rows, origin)
            if arm in ("A", "B"):
                label = "archive_bright"
                rows = carried[arm, label]
                if needs_archive:
                    rows = replay(brain, retina, gain, cold, cold_adapt, [gray(204)] * 14,
                                  arm, label, 0, extra, check, mn9, 6)
                    origin = "short_archive_full_window"
                else:
                    origin = "attempt1_archive_full_window"
                save(arm, label, rows, origin)
            if missing or needs_archive:
                del brain, retina

    def same(a, b, label):
        row_a, row_b = records[a, label], records[b, label]
        if label == "closed_loop":
            row_a, row_b = row_a[:1], row_b[:1]
        return [r["state_sha256"] for r in row_a] == [r["state_sha256"] for r in row_b]

    natural = ("black", "gray", "right", "left")
    checks = {f"{a}{b}_{k}": same(a, b, k) for a, b in (("A", "C"), ("B", "D"))
              for k in (*natural, "closed_loop")}
    checks |= {"AB_black": same("A", "B", "black"), "AB_pulse": same("A", "B", "pulse"),
               "CD_pulse": same("C", "D", "pulse")}
    checks["visual_expected"] = all(
        (all_stats[f"{arm}_{k}"]["total_retina_spikes"] > 0) ==
        (arm in ("B", "D") and k != "black") for arm in CONFIG["arm_fixes"] for k in natural)
    checks["pulse_expected"] = all((all_stats[f"{a}_pulse"]["total_mn9_spikes"] > 0) == (a in ("C", "D"))
                                   for a in CONFIG["arm_fixes"])
    ok = all(checks.values())
    write_json(out / "factorial_summary.json",
               {"status": "PASS" if ok else "FAILED", "checks": checks, "condition_totals": all_stats,
                "input_record_provenance": used, "short_measurement_frames": MEASURE,
                "initial_attempt": "FAILED wall budget 360 s; raw negative preserved",
                "historical_bright_compared_arms": ["A", "B"]})
    return 0 if ok else 3
