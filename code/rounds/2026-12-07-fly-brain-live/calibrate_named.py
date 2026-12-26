"""Fix one activity scale per named channel, so every scene is comparable.

Without a single fixed scale each scene normalises to itself and differences
disappear. The scale is the 95th percentile of |activity| over a 7-scene sweep.

    python calibrate_named.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import named
from viz import Brain, SCENES
from arena import Arena, Layout, sweep

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "named_scale_legacy_diagnostic.npz"


def main():
    brain = Brain()
    declared = named.read_declared()
    idx = named.slot_indices(declared)
    samples = {k: [] for k in idx}
    for scene in SCENES:
        work = HERE / "work_calib" / scene.key
        work.mkdir(parents=True, exist_ok=True)
        arena = Arena(Layout(**scene.layout_kwargs), work / "maps")
        try:
            if scene.pre_forward > 0 and scene.layout_kwargs.get("target", True):
                arena.forward_to(scene.pre_forward)
            state = brain.state(1)
            for _ in range(6):
                rgb, stats = sweep(arena, brain.net.directions)
                state = brain.step(rgb, state, blank=scene.blank,visible=stats['visible_mask'])
                act = named.activity(state, idx)
                for k, v in act.items():
                    samples[k].append(abs(v))
        finally:
            arena.close()
        print(f"  {scene.key} done", flush=True)

    scale = {k: float(max(np.percentile(v, 95), 1e-6)) for k, v in samples.items()}
    np.savez(OUT, **scale)
    print(json.dumps({k: f"{v:.2e}" for k, v in scale.items()}, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
