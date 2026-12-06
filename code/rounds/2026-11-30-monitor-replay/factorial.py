"""Evaluate four actual loop copies on paired inputs and two real game tics."""
import csv
import hashlib
import json

import numpy as np

from prepare_copies import CONFIG, load_arm, write_json

MS = CONFIG["frame_ms"]
WARM = CONFIG["warm_black_frames"]
N = CONFIG["measurement_frames"]


def black():
    return np.zeros((480, 640, 3), np.uint8)


def gray(value):
    return np.full((480, 640, 3), value, np.uint8)


def grating(sign, origin=0, step_px=8):
    x = np.arange(640)
    return [np.broadcast_to(
        np.where((x - origin - sign * step_px * i) % 64 < 32, 230, 25).astype("u1")[None, :, None],
        (480, 640, 3)).copy() for i in range(N)]


def digest(*items):
    h = hashlib.sha256()
    for item in items:
        data = np.asarray(item)
        h.update(str(data.dtype).encode())
        h.update(str(data.shape).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def fixture_type(frames):
    class FixtureGame:
        def __init__(self, scenario):
            self.game = self
            self.frame = 0

        def is_episode_finished(self):
            return False

        def pixels(self):
            return frames[self.frame]

        def observation(self):
            return {"health": 100, "kills": 0}

        def act(self, action):
            self.frame += 1

        def close(self):
            pass

    return FixtureGame


def run_condition(out, module, arm, label, frames, warm, pulse, check):
    original_brain, original_game, original_retina = module.StimBrain, module.Game, module.Retina
    samples = []
    neural_ms = module.NEURAL_MS_PER_TIC if frames is None else MS
    monitor = {}
    targets = json.loads(module.MANIFEST.read_text(encoding="utf-8"))["readouts"]
    mn9 = next(r["index"] for r in targets if r["type"] == "MN9")

    def retina(*args, **kw):
        item = original_retina(*args, **kw)
        monitor["retina"] = item
        return item

    class CapturingBrain(original_brain):
        def step(self, response, duration_ms, **kw):
            check()
            tick = len(samples)
            if pulse:
                self.clear_stim()
                if tick == warm:
                    if self.active_flag[mn9]:
                        raise RuntimeError(f"MN9 index {mn9} already active in pulse baseline")
                    self.add_stim([mn9], 30)
            spike, elapsed = super().step(response, duration_ms, **kw)
            idx = self.retina
            effective = kw["retina_gain_vec"]
            expected = monitor["retina"].rgain * (CONFIG["retina_gain"] if arm in ("B", "D") else 1)
            assert idx.shape == response.shape == effective.shape == (len(np.unique(idx)),)
            assert np.array_equal(effective, expected)
            assert np.array_equal(self.drive[idx], self.luminance * effective)
            arr = {"response": response.copy(), "drive": self.drive[idx].copy(), "gain": effective.copy(),
                   "v": self.v[idx].copy(), "g": self.g[idx].copy(), "spike": spike[idx].copy(),
                   "active": self.active_flag[idx].copy()}
            row = {"arm": arm, "condition": label, "frame": tick, "measurement": tick >= warm,
                   "sim_ms": self.sim_ms, "frame_ms": duration_ms, "n_retina": len(idx),
                   "gain_min": float(effective.min()), "gain_max": float(effective.max()),
                   "drive_p95": float(np.quantile(arr["drive"], .95)), "drive_max": float(arr["drive"].max()),
                   "hill_near_upper_fraction": float((response >= .99 / 1.35).mean()),
                   "hill_p95": float(np.quantile(response, .95)),
                   "v_max_mv": float(arr["v"].max()), "retina_active": int(arr["active"].sum()),
                   "retina_spiking": int((arr["spike"] > 0).sum()), "retina_spikes": int(arr["spike"].sum()),
                   "retina_rate_p95_hz": float(np.quantile(arr["spike"], .95) * 1000 / duration_ms),
                   "retina_near_ceiling_fraction": float((arr["spike"] * 1000 / duration_ms >= 409.09).mean()),
                   "all_spikes": int(spike.sum()), "mn9_index": mn9, "mn9_active": int(self.active_flag[mn9]),
                   "mn9_spikes": int(spike[mn9]), "mn9_v_mv": float(self.v[mn9]),
                   "mn9_drive_mv_equiv": float(self.drive[mn9]),
                   "input_sha256": digest(response),
                   "state_sha256": digest(self.v, self.g, self.drive, self.refractory, self.active_flag, spike)}
            samples.append((row, arr))
            monitor["index"] = idx.copy()
            monitor["ids"] = self.ids[idx].copy()
            monitor["left"] = monitor["retina"].left.copy()
            monitor["ol_sensory"] = self.superclass == "ol_sensory"
            if "ever" not in monitor:
                monitor["ever"] = np.zeros(self.n, bool)
            if tick >= warm:
                monitor["ever"] |= spike > 0
            return spike, elapsed

    module.StimBrain, module.Retina = CapturingBrain, retina
    if frames is not None:
        module.Game = fixture_type(frames)
    try:
        module.run(ticks=2 if frames is None else len(frames), view=False, neural_ms=neural_ms,
                   retina_gain=CONFIG["retina_gain"], log_path=out / "loop_logs" / f"{arm}_{label}.csv")
    finally:
        module.StimBrain, module.Game, module.Retina = original_brain, original_game, original_retina
    arrays = {k: np.stack([s[1][k] for s in samples]) for k in samples[0][1]}
    with (out / "factorial_raw" / f"{arm}_{label}.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays, retina_index=monitor["index"], retina_body_id=monitor["ids"],
                            production_left=monitor["left"])
    return [s[0] for s in samples], {"ever_retina_spiking": int(monitor["ever"][monitor["index"]].sum()),
                                    "ever_ol_sensory_spiking": int(monitor["ever"][monitor["ol_sensory"]].sum())}


def run(out, check):
    (out / "loop_logs").mkdir(exist_ok=False)
    (out / "factorial_raw").mkdir(exist_ok=False)
    dark = black()
    arms = CONFIG["arm_fixes"]
    conditions = {
        "closed_loop": (None, 0, False),
        "black": ([dark] * (WARM + N), WARM, False),
        "gray": ([dark] * WARM + [gray(128)] * N, WARM, False),
        "right": ([dark] * WARM + grating(1), WARM, False),
        "left": ([dark] * WARM + grating(-1), WARM, False),
        "pulse": ([dark] * (WARM + N), WARM, True),
        "archive_bright": ([gray(204)] * 14, 6, False),
    }
    results, stats = {}, {}
    with (out / "factorial_results.csv").open("x", newline="", encoding="utf-8") as f:
        writer = None
        for arm in arms:
            module = load_arm(arm, "loop")
            for label, (frames, warm, pulse) in conditions.items():
                check()
                rows, rates = run_condition(out, module, arm, label, frames, warm, pulse, check)
                results[arm, label] = rows
                stats[f"{arm}_{label}"] = rates | {
                    "total_retina_spikes": sum(x["retina_spikes"] for x in rows if x["measurement"]),
                    "total_mn9_spikes": sum(x["mn9_spikes"] for x in rows if x["measurement"])}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(arm, label, stats[f"{arm}_{label}"], flush=True)

    def same(a, b, label):
        rows = list(zip(results[a, label], results[b, label]))
        if label == "closed_loop":
            rows = rows[:1]
        return all(x["state_sha256"] == y["state_sha256"] for x, y in rows)

    natural = ("black", "gray", "right", "left", "archive_bright")
    comparisons = {f"{x}{y}_{label}": same(x, y, label)
                   for x, y in (("A", "C"), ("B", "D")) for label in (*natural, "closed_loop")}
    comparisons["AB_black"] = same("A", "B", "black")
    comparisons["AB_pulse"] = same("A", "B", "pulse")
    comparisons["CD_pulse"] = same("C", "D", "pulse")
    comparisons["visual_expected"] = all(
        stats[f"{a}_{label}"]["total_retina_spikes"] == 0 if a in ("A", "C") or label == "black"
        else stats[f"{a}_{label}"]["total_retina_spikes"] > 0
        for a in arms for label in natural)
    comparisons["pulse_expected"] = all(
        (stats[f"{a}_pulse"]["total_mn9_spikes"] > 0) == (a in ("C", "D")) for a in arms)
    ok = all(comparisons.values())
    write_json(out / "factorial_summary.json", {"status": "PASS" if ok else "FAILED",
                                              "checks": comparisons, "condition_totals": stats})
    return 0 if ok else 3
