"""Dump per-step named-channel activity for every scene to CSV (no rendering)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import named
from showcase import run_scene, SCALE, WEIGHTS
from viz import Brain, SCENES

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "scene_metrics.csv"


def main():
    brain = Brain()
    weight = np.load(WEIGHTS)["weight"]
    scale = named.load_scale(SCALE)
    rows = []
    for scene in SCENES:
        frames, _ = run_scene(brain, weight, scale, scene, 8, HERE / "work", drive="trained")
        for i, f in enumerate(frames):
            rows.append(dict(scene=scene.label, key=scene.key, step=i + 1,
                             attack=f["raw"]["attack"], left=f["raw"]["left"],
                             right=f["raw"]["right"], forward=f["raw"]["forward"],
                             back=f["raw"]["back"],
                             n_attack=f["norm"]["attack"], n_left=f["norm"]["left"],
                             n_right=f["norm"]["right"], n_forward=f["norm"]["forward"],
                             n_back=f["norm"]["back"],
                             distance=f["distance"], covered=f["covered"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")
    for scene in SCENES:
        sel = [r for r in rows if r["key"] == scene.key]
        print(f"{scene.label:12s} 开火{np.mean([r['n_attack'] for r in sel]):.2f} "
              f"左{np.mean([r['n_left'] for r in sel]):.2f} "
              f"右{np.mean([r['n_right'] for r in sel]):.2f} "
              f"前进{np.mean([r['n_forward'] for r in sel]):.2f} "
              f"后退{np.mean([r['n_back'] for r in sel]):.2f}")


if __name__ == "__main__":
    main()