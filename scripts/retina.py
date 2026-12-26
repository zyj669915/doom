"""Fixed compound-eye projection with an acceptance angle (receptive field).

The ommatidial directions themselves are unchanged (they come from the connectome
graph). Only the readout of each ommatidium changes: instead of one bilinear
sample it averages the pixels inside its receptive field. No learned parameter,
no detector, no target information.
"""
import numpy as np

from arena import NEUTRAL_RGB


def project_pooled(directions, frame, cam, base_yaw=0.0, radius=2):
    """One camera -> (n_dirs, 3) mean RGB inside a (2r+1)^2 receptive field."""
    def wrap(d):
        return (d + 180) % 360 - 180
    yaw = np.deg2rad(wrap(cam[3] - base_yaw))
    pitch = np.deg2rad(cam[4])
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    up = np.cross(f, left)
    h, w = frame.shape[:2]
    focal = (w / 2) / np.tan(np.deg2rad(cam[5] / 2))
    zz = directions @ f
    x = (w - 1) / 2 - focal * (directions @ left) / np.maximum(zz, 1e-9)
    y = (h - 1) / 2 - focal * (directions @ up) / np.maximum(zz, 1e-9)
    rgb = np.full((len(directions), 3), NEUTRAL_RGB, np.float32)
    valid = zz > 0
    acc = np.zeros((len(directions), 3), np.float64)
    cnt = np.zeros(len(directions))
    img = frame.astype(np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            u = x + dx
            v = y + dy
            ok = valid & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
            i = np.clip(u.astype(int), 0, w - 2)
            j = np.clip(v.astype(int), 0, h - 2)
            a = (u - i)[:, None]
            b = (v - j)[:, None]
            px = ((1 - a) * (1 - b) * img[j, i] + a * (1 - b) * img[j, i + 1]
                  + (1 - a) * b * img[j + 1, i] + a * b * img[j + 1, i + 1]) / 255.
            acc[ok] += px[ok]
            cnt[ok] += 1
    hit = cnt > 0
    rgb[hit] = (acc[hit] / cnt[hit, None]).astype(np.float32)
    return rgb, hit, cnt
