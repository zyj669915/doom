"""Run official CAOS motion measurement on the R5 MaleCNS transfer."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from flycns.compiled import read_compiled
from flycns.dynamics.graded import GradedTorch
from flycns.eyes import build_eyes
from flycns.flyvis import load_ensemble
from flycns.motion import COLUMN_DEG, SPEEDS_COLUMNS, selectivity_on_eye
from flycns.optic_lobe import build_optic_lobe, unit_directions

from bench import publish


class GradedInstrument(GradedTorch):
    def run_batch(self, stimulus, initial, record):
        result = super().run_batch(stimulus, initial, record)
        self.last_response = result
        self.last_intensity = stimulus
        return result


def run(args):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=False)
    graph = read_compiled(args.r5 / "compiled")
    lobe = build_optic_lobe(graph, load_ensemble(), model=0)
    geometry = json.loads((args.r5 / "eye_geometry.json").read_text())
    eyes = build_eyes(graph["column_side"], graph["column_hex"], graph["column_kind"], geometry)
    directions = np.full((len(graph["column_side"]), 3), np.nan)
    for eye in (eyes["left"], eyes["right"]):
        directions[eye.column_index] = eye.directions
    unit_dirs, _ = unit_directions(lobe, directions)
    engine = GradedInstrument(lobe.network, .005, device="cuda")
    steady = engine.steady_state(2., .5).cpu().numpy()
    for side in ("left", "right"):
        eye = eyes[side]
        for speed in SPEEDS_COLUMNS:
            start = time.perf_counter()
            res = selectivity_on_eye(engine, lobe, eye, steady, unit_dirs, lobe.side,
                                     speeds_columns=(speed,))
            voltage = engine.last_response
            off_on_peaks = np.stack([np.max(voltage[polarity::2] - steady[res.unit],
                                           axis=(0, 1)) for polarity in (0, 1)], axis=1)
            name = f"{side}_{speed:g}"
            np.savez_compressed(args.output / f"{name}.npz", unit=res.unit, cell_type=res.unit_type.astype(str),
                                x_deg=res.x_deg, y_deg=res.y_deg, dsi_off_on=res.dsi,
                                preferred_off_on_deg=res.preferred_deg, peak_above_gray_off_on=off_on_peaks,
                                stimulus=engine.last_intensity, activities=voltage)
            classes = {}
            for cell in np.unique(res.unit_type):
                selected = res.unit_type == cell
                classes[str(cell)] = {
                    "units": int(selected.sum()),
                    "median_dsi_off_on": np.median(res.dsi[selected], axis=0).tolist(),
                    "median_peak_above_gray_off_on": np.median(off_on_peaks[selected], axis=0).tolist(),
                    **res.summary()[cell],
                }
            publish(args.output, f"{name}.json", {
                "side": side, "speed_columns_s": speed, "speed_deg_s": speed * COLUMN_DEG,
                "seconds": time.perf_counter() - start, "classes": classes,
                "finite": bool(np.isfinite(voltage).all()), "stimulus_shape": list(engine.last_intensity.shape),
            })
            print(name, len(res.unit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    run(parser.parse_args())
