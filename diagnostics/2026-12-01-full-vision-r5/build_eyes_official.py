"""R5: measure official eye geometry from syn-points, build eyes, save directions."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from flycns.compiled import read_compiled
from flycns.eyes import build_eyes, measure_geometry

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
RAW = ROOT / "raw"
OUT = ROOT / "compiled"


def main():
    syn = RAW / "syn-points-male-cns-v1.0-minconf-0.5.feather"
    geo_file = ROOT / "eye_geometry.json"
    if geo_file.exists():
        geometry = json.loads(geo_file.read_text(encoding="utf-8"))
        print("geometry loaded")
    else:
        t0 = time.time()
        geometry = measure_geometry(syn, geo_file, progress=lambda m: None)
        print("geometry seconds", round(time.time() - t0, 1))
    g = read_compiled(OUT)
    eyes = build_eyes(g["column_side"], g["column_hex"], g["column_kind"], geometry, dorsal_rim_code=3)
    left, right = eyes["left"], eyes["right"]
    print("left columns", len(left.column_index), "right", len(right.column_index))
    print("left az range", float(left.azimuth_deg.min()), float(left.azimuth_deg.max()))
    print("right az range", float(right.azimuth_deg.min()), float(right.azimuth_deg.max()))
    np.savez_compressed(ROOT / "eye_directions.npz",
                        left_column=left.column_index, left_direction=left.directions,
                        left_az=left.azimuth_deg, left_el=left.elevation_deg,
                        right_column=right.column_index, right_direction=right.directions,
                        right_az=right.azimuth_deg, right_el=right.elevation_deg,
                        axes=np.array(list(eyes["axes"].items()), dtype=object))
    summary = {"left": len(left.column_index), "right": len(right.column_index),
               "left_az": [float(left.azimuth_deg.min()), float(left.azimuth_deg.max())],
               "right_az": [float(right.azimuth_deg.min()), float(right.azimuth_deg.max())],
               "delta_phi_left": left.delta_phi_deg, "delta_phi_right": right.delta_phi_deg,
               "axes": eyes["axes"],
               "left_orientation": left.orientation, "right_orientation": right.orientation}
    (ROOT / "eye_geometry_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("left", "right", "left_az", "right_az", "delta_phi_left", "delta_phi_right")}, indent=1))


if __name__ == "__main__":
    main()
