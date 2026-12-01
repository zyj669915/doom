"""T14: retina encoding audit, input layer only. No brain solver is stepped.

Models compared:
  A = current run-time formula: rel = lum/(lum + adapt_beta*adapt); Hill; adapt on.
  B = retina.step(frame, adapt=False): Hill on absolute luminance, adaptation off.
Both use the same lattice sampler, blur, eye gain and Hill k, so the only
difference is the adaptation/normalisation stage.

Frames: synthetic bars (known geometry), original panel room at five bearings,
basic scenario, black, near-black RGB(7,7,7) and uniform grey.
"""
from __future__ import annotations

import csv
import math
import os
import sys
from pathlib import Path

import numpy as np

if r"D:\fly\doomfly" not in sys.path:
    sys.path.insert(0, r"D:\fly\doomfly")

from shared import GRAPH, arm, write_json


def _room_frames(out, angles):
    """Render the original panel room at requested bearings."""
    import vizdoom as vzd
    from arena_pilot import PanelNative, pack_wad

    frames = {}
    base = Path.cwd()
    for deg in angles:
        y = int(round(336.0 * math.tan(math.radians(deg))))
        d = Path(base) / f"room_{deg:+03d}"
        d.mkdir(exist_ok=True)
        os.chdir(d)
        name = "right_panel.wad" if y < 0 else "left_panel.wad"
        p = Path(name)
        if p.exists():
            p.unlink()
        pack_wad(p, y)
        native = PanelNative(41047, y)
        frames[deg] = native.pixels()
        native.close()
        os.chdir(base)
    return frames


def _basic_frame(seed=41027):
    from doom.game import Game
    g = Game(seed=seed, scenario="basic", spectator=True)
    try:
        return g.pixels().copy()
    finally:
        g.close()


def _synth(bg, target, side):
    img = np.full((480, 640, 3), int(round(bg * 255)), np.uint8)
    x0, x1 = (90, 210) if side == "left" else (430, 550)
    img[150:330, x0:x1] = int(round(target * 255))
    return img


def _stats(resp, ret, rgb, lum, blurred):
    drive = 20.0 * ret.rgain * resp
    left, right = ret.left, ret.right
    d = float(np.mean(blurred - lum))
    return {
        "rgb_mean": round(float(rgb.mean()), 3),
        "rgb_min": int(rgb.min()),
        "rgb_max": int(rgb.max()),
        "lum_p5": round(float(np.percentile(lum, 5)), 4),
        "lum_p50": round(float(np.percentile(lum, 50)), 4),
        "lum_p95": round(float(np.percentile(lum, 95)), 4),
        "blur_delta": round(d, 6),
        "resp_p5": round(float(np.percentile(resp, 5)), 4),
        "resp_p50": round(float(np.percentile(resp, 50)), 4),
        "resp_p95": round(float(np.percentile(resp, 95)), 4),
        "resp_std": round(float(resp.std()), 4),
        "frac_gt_065": round(float(np.mean(resp > 0.65)), 4),
        "frac_gt_09": round(float(np.mean(resp > 0.9)), 4),
        "frac_lt_002": round(float(np.mean(resp < 0.02)), 4),
        "contrast_range": round(float(np.percentile(resp, 95) - np.percentile(resp, 5)), 4),
        "adapt_mean": round(float(ret.adapt.mean()), 4),
        "drive_mean": round(float(drive.mean()), 3),
        "drive_p50": round(float(np.percentile(drive, 50)), 3),
        "left_resp_mean": round(float(resp[left].mean()), 4),
        "right_resp_mean": round(float(resp[right].mean()), 4),
        "left_drive_mean": round(float(drive[left].mean()), 3),
        "right_drive_mean": round(float(drive[right].mean()), 3),
        "drive_ratio_LR": round(float(drive[left].mean() / max(drive[right].mean(), 1e-9)), 3),
    }


def _roi_stats(resp, ret, bar_side):
    """Synthetic ROI: bar columns are known in node space, not thresholded."""
    nu = ret.node_uv
    half = (ret.n_left_nodes,)  # nodes 0..n_left-1 are left eye
    on_bar = np.zeros(len(nu), bool)
    xs = nu[:, 0]
    on_bar |= (xs > 0.14) & (xs < 0.33)
    node_resp = np.zeros(len(nu), np.float32)
    node_resp[ret.cell_node] = resp
    target = node_resp[on_bar]
    bg = node_resp[~on_bar]
    return {
        "target_resp_mean": round(float(target.mean()), 4),
        "bg_resp_mean": round(float(bg.mean()), 4),
        "target_bg_ratio": round(float(target.mean() / max(bg.mean(), 1e-6)), 3),
        "target_resp_p95": round(float(np.percentile(target, 95)), 4),
        "bg_resp_p95": round(float(np.percentile(bg, 95)), 4),
    }


def run(out, check):
    check()
    uv = np.load(GRAPH)["uv"]
    retina_mod = arm("D", "retina")
    ret = retina_mod.Retina(uv, mode="lattice")

    angles = [-30, -15, 0, 15, 30]
    rooms = _room_frames(out, angles)
    basic = _basic_frame()
    check()

    frames = []
    for bg in (0.02, 0.08, 0.25, 0.60):
        for tgt in (0.30, 0.60, 0.90):
            for side in ("left", "right"):
                frames.append((f"synth_bg{bg:.2f}_tgt{tgt:.2f}_{side}", "synthetic",
                               dict(bg=bg, target=tgt, side=side), _synth(bg, tgt, side)))
    for deg, img in rooms.items():
        frames.append((f"room_{deg:+03d}", "room", dict(angle=deg), img))
    frames.append(("basic_41027", "basic", dict(angle=0), basic))
    frames.append(("control_black", "control", dict(angle=0), np.zeros((480, 640, 3), np.uint8)))
    frames.append(("control_nearblack", "control", dict(angle=0), np.full((480, 640, 3), 7, np.uint8)))
    frames.append(("control_grey", "control", dict(angle=0), np.full((480, 640, 3), 128, np.uint8)))

    rows = []
    for fid, family, meta, rgb in frames:
        check()
        lum = retina_mod.linear_luma(rgb)
        blurred = ret._blurred(rgb)
        for model in ("A", "B"):
            ret.reset()
            first = None
            resp = None
            for i in range(40):
                resp = ret.step(rgb, adapt=(model == "A"))
                if i == 0:
                    first = resp.copy()
            row = dict(frame=fid, family=family, model=model,
                       bg=meta.get("bg", ""), target=meta.get("target", ""),
                       side=meta.get("side", ""), angle=meta.get("angle", ""),
                       resp_first_p50=round(float(np.percentile(first, 50)), 4),
                       resp_first_gt065=round(float(np.mean(first > 0.65)), 4))
            row.update(_stats(resp, ret, rgb, lum, blurred))
            if family == "synthetic":
                row.update(_roi_stats(resp, ret, meta["side"]))
            else:
                row.update({"target_resp_mean": "", "bg_resp_mean": "",
                            "target_bg_ratio": "", "target_resp_p95": "", "bg_resp_p95": ""})
            rows.append(row)

    keys = list(rows[0])
    with (out / "retina_ablation.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # Aggregate verdicts on the two questions the task asks.
    def agg(model, family=None):
        sel = [r for r in rows if r["model"] == model and (family is None or r["family"] == family)]
        return {k: round(float(np.mean([r[k] for r in sel])), 4) for k in
                ("resp_p5", "resp_p50", "resp_p95", "resp_std", "contrast_range",
                 "frac_gt_065", "frac_gt_09", "frac_lt_002", "adapt_mean")}

    summary = {
        "models": {"A": "adapt on: rel=lum/(lum+0.5*adapt+1e-4), Hill(0.35)",
                   "B": "adapt off: rel=lum, Hill(0.35)"},
        "frames": len(frames), "rows": len(rows),
        "aggregate": {m: {"all": agg(m), "synthetic": agg(m, "synthetic"), "room": agg(m, "room"),
                          "control": agg(m, "control")} for m in ("A", "B")},
        "eye": {"left_cells": ret.eye_stats["left_cells"], "right_cells": ret.eye_stats["right_cells"],
                "gain_left": ret.eye_stats["gain_left"], "gain_right": ret.eye_stats["gain_right"]},
        "static_information": {
            "A_steady_median_response": agg("A")["resp_p50"],
            "A_steady_response_range": agg("A")["contrast_range"],
            "B_steady_median_response": agg("B")["resp_p50"],
            "B_steady_response_range": agg("B")["contrast_range"],
        },
    }
    write_json(out / "retina_summary.json", summary)
    print("T14 done:", summary["static_information"], flush=True)
