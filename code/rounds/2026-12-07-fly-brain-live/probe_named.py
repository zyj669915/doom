"""Probe: which declared cells actually carry visual signal in this model?

Prints, for every declared group, the max |activity| reached in each scene.
A group whose value is flat across scenes cannot be decoded into an action --
that is a finding, not a bug to paper over.

    python probe_named.py [--steps 10]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import named
from viz import Brain, SCENES
from arena import Arena, Layout, sweep

HERE = Path(__file__).resolve().parent


def groups(declared):
    g = {}
    for k, v in declared.items():
        for side in ("L", "R"):
            sub = [i for i, s in v if s == side]
            if sub:
                g[f"{k}_{side}"] = np.array(sub)
        g[k] = np.array([i for i, _ in v])
    return g


def main(args):
    brain = Brain()
    net = brain.net
    declared = named.read_declared()
    g = groups(declared)
    print("declared indices in range:", all(0 <= i < net.n for v in g.values() for i in v))

    table = {}
    for scene in SCENES:
        work = HERE / "work_probe" / scene.key
        work.mkdir(parents=True, exist_ok=True)
        arena = Arena(Layout(**scene.layout_kwargs), work / "maps")
        try:
            if scene.pre_forward > 0 and scene.layout_kwargs.get("target", True):
                arena.forward_to(scene.pre_forward)
            state = brain.state(1)
            peak = {k: 0.0 for k in g}
            last = {}
            for t in range(args.steps):
                rgb, stats = sweep(arena, net.directions)
                state = brain.step(rgb, state, blank=scene.blank,visible=stats['visible_mask'])
                for k, idx in g.items():
                    v = float(np.mean(state[idx]))
                    peak[k] = max(peak[k], abs(v))
                    last[k] = v
            table[scene.key] = (peak, last)
        finally:
            arena.close()

    keys = list(g)
    print("\npeak |activity| per scene")
    print(f"{'group':<12}" + "".join(f"{s.key:>10}" for s in SCENES) + "     spread")
    for k in keys:
        vals = [table[s.key][0][k] for s in SCENES]
        spread = (max(vals) - min(vals)) / (max(vals) + 1e-12)
        print(f"{k:<12}" + "".join(f"{v:>10.2e}" for v in vals) + f"   {spread:6.2f}")

    print("\nlast-step activity per scene")
    print(f"{'group':<12}" + "".join(f"{s.key:>10}" for s in SCENES))
    for k in keys:
        vals = [table[s.key][1][k] for s in SCENES]
        print(f"{k:<12}" + "".join(f"{v:>10.2e}" for v in vals))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=10)
    main(p.parse_args())
