"""R5 visual bridge: Doom 640x480 frame -> official CAOS eye directions.

Each real eye column has a measured unit direction in the body frame (x forward,
y left, z up) from the release synapse geometry. A Doom frame is a pinhole image
of the head-centred panorama with 90 deg horizontal FOV, so a column looking at
(az, el) samples the pixel at that bearing. This replaces R4's rank-normalised
hex approximation, which is the suspected source of the left/right asymmetry.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
HFOV_HALF = 45.0
W, H = 640, 480
VFOV_HALF = np.degrees(np.arctan(np.tan(np.radians(HFOV_HALF)) * H / W))


def load_eye_directions():
    z = np.load(ROOT / "eye_directions.npz", allow_pickle=True)
    n = int(max(z["left_column"].max(), z["right_column"].max())) + 1
    direction = np.zeros((n, 3)); direction[:, 0] = 1.0
    az = np.zeros(n); el = np.zeros(n); side = np.zeros(n, dtype=np.uint8)
    direction[z["left_column"]] = z["left_direction"]; az[z["left_column"]] = z["left_az"]
    el[z["left_column"]] = z["left_el"]; side[z["left_column"]] = 1
    direction[z["right_column"]] = z["right_direction"]; az[z["right_column"]] = z["right_az"]
    el[z["right_column"]] = z["right_el"]; side[z["right_column"]] = 2
    # the release stores azimuth toward the eye's own side; convert to the body frame
    az = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))
    el = np.degrees(np.arcsin(np.clip(direction[:, 2], -1, 1)))
    return direction, az, el, side


def perspective_lookup(direction, width=W, height=H):
    """True pinhole projection; rays outside the rendered frame are unobserved.

    Historical R5/R6 clamped outside-FOV rays to the screen border. This produced
    fictitious observations for the majority of the compound eye. Do not retain
    that behaviour in new game runs. A real panorama is still preferable.
    """
    forward, left, up = np.asarray(direction).T
    focal = (width / 2.0) / np.tan(np.radians(HFOV_HALF))
    denom = np.maximum(forward, 1e-9)
    u = (width - 1) / 2.0 - focal * left / denom
    v = (height - 1) / 2.0 - focal * up / denom
    visible = (forward > 0) & (u >= 0) & (u <= width-1) & (v >= 0) & (v <= height-1)
    # Safe array indices only. Values at invalid indices are replaced by neutral.
    return np.clip(u,0,width-1),np.clip(v,0,height-1),visible


def frame_to_columns(frame, direction, gain=1.0):
    gray = frame.astype(np.float32).mean(axis=2) / 255.0
    h,w = gray.shape
    u,v,visible = perspective_lookup(direction,w,h)
    x0 = np.floor(u).astype(int); y0 = np.floor(v).astype(int)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = u - x0, v - y0
    val = (gray[y0, x0] * (1 - fx) * (1 - fy) + gray[y0, x1] * fx * (1 - fy)
           + gray[y1, x0] * (1 - fx) * fy + gray[y1, x1] * fx * fy)
    return np.where(visible, 0.5 + gain * (val - 0.5), 0.5)


def main():
    direction, az, el, side = load_eye_directions()
    out = {"columns": int(len(az)), "left": int((side == 1).sum()), "right": int((side == 2).sum()),
           "hfov_half_deg": HFOV_HALF, "vfov_half_deg": float(VFOV_HALF),
           "left_az_range": [float(az[side == 1].min()), float(az[side == 1].max())],
           "right_az_range": [float(az[side == 2].min()), float(az[side == 2].max())],
           "source": "CAOS measured eye geometry from official syn-points"}
    (ROOT / "visual_bridge_official.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()


