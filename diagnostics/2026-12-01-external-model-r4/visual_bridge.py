"""Engineering visual bridge: Doom frame -> the release's 1,771 eye columns.

CAOS's own eye model needs the 13 GB synapse-point table (column centres and head
landmarks). Here each column's viewing direction is an explicitly engineered
approximation from its release hex coordinates: the horizontal hex axis maps to
azimuth inside the eye's own half-field (left eye 5..100 deg left, right eye
5..100 deg right), the vertical axis maps to elevation. Both eyes sample the same
Doom panorama. This is a declared engineering mapping, not CAOS's measured eye.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
AZ_HALF = 100.0
EL_HALF = 50.0
FOV_X = 45.0   # Doom horizontal half-FOV, degrees
FOV_Y = 30.0


def column_angles():
    z = np.load(ROOT / "r4_lite_graph.npz")
    side, hexes = z["column_side"], z["column_hex"].astype(np.float64)
    az = np.zeros(len(side)); el = np.zeros(len(side))
    for s, sign in ((1, 1.0), (2, -1.0)):
        idx = np.flatnonzero(side == s)
        u = hexes[idx, 0] + hexes[idx, 1] / 2.0
        v = hexes[idx, 1] * np.sqrt(3) / 2.0
        # rank-normalise each axis to the eye's own field
        ru = (np.argsort(np.argsort(u)) + 0.5) / len(idx)
        rv = (np.argsort(np.argsort(v)) + 0.5) / len(idx)
        az[idx] = sign * (5.0 + ru * (AZ_HALF - 5.0))
        el[idx] = (rv - 0.5) * 2 * EL_HALF
    return az, el


def frame_to_columns(frame: np.ndarray, az: np.ndarray, el: np.ndarray) -> np.ndarray:
    gray = frame.astype(np.float32).mean(axis=2)
    px = 320.0 + az / FOV_X * 320.0
    py = 240.0 - el / FOV_Y * 240.0
    px = np.clip(px, 0, 639); py = np.clip(py, 0, 479)
    x0 = np.floor(px).astype(int); y0 = np.floor(py).astype(int)
    x1 = np.minimum(x0 + 1, 639); y1 = np.minimum(y0 + 1, 479)
    fx, fy = px - x0, py - y0
    val = (gray[y0, x0] * (1 - fx) * (1 - fy) + gray[y0, x1] * fx * (1 - fy)
           + gray[y1, x0] * (1 - fx) * fy + gray[y1, x1] * fx * fy)
    return 0.5 + (val - 110.0) / 255.0


def main():
    az, el = column_angles()
    out = {"azimuth_deg": az.round(2).tolist(), "elevation_deg": el.round(2).tolist(),
           "note": "engineered from release hex; not the CAOS measured eye model"}
    (ROOT / "visual_bridge_columns.json").write_text(json.dumps(out), encoding="utf-8")
    print(len(az), az.min(), az.max(), el.min(), el.max())


if __name__ == "__main__":
    main()
