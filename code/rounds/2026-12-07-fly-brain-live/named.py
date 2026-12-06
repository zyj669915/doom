"""Named-cell readout: the interface the upstream project already declares.

`manifest.json` ships a `readouts` block listing 14 individually identified
neurons and what each is supposed to do:

    biological-role comparison : DNa02 turn | DNp09, MDN motion | MN9 attack
    explicit visual-neuron BCI : DNp20 R-L turns | DNpe017 rate moves forward
                                 DNpe017 spikes press attack

Nothing here is invented. Every channel below is one of those declared cells,
looked up by body id, so each action can be traced back to an actual neuron.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1")

# slot -> which declared cells feed it, and which mode the upstream file calls it
SLOTS = [
    dict(key="attack", label="开火", cell="MN9", mode="BCI"),
    dict(key="left", label="左转", cell="DNa02", mode="bio", side="L"),
    dict(key="right", label="右转", cell="DNa02", mode="bio", side="R"),
    dict(key="forward", label="前进", cell="DNpe017", mode="BCI"),
    dict(key="back", label="后退", cell="MDN", mode="bio"),
]

# cells drawn on the brain but not shown as action slots
EXTRA = ["DNp09", "DNp20"]


def read_declared(root=ROOT):
    """type -> [(graph index, side), ...] straight out of the manifest."""
    man = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for r in man.get("readouts", []):
        out.setdefault(r["type"], []).append((int(r["index"]), r["side"]))
    return out


def slot_indices(declared):
    """Resolve SLOTS to graph indices."""
    idx = {}
    for s in SLOTS:
        cells = declared.get(s["cell"], [])
        if "side" in s:
            cells = [(i, side) for i, side in cells if side == s["side"]]
        idx[s["key"]] = np.array([i for i, _ in cells], dtype=np.int64)
    return idx


def activity(state, idx):
    """Mean membrane state of each slot's cells. state is (n, batch)."""
    s = np.asarray(state)
    if s.ndim == 2:
        s = s[:, 0]
    return {k: float(np.mean(s[v])) if len(v) else 0.0 for k, v in idx.items()}


def load_scale(path):
    if Path(path).exists():
        z = np.load(path, allow_pickle=False)
        return {k: float(z[k]) for k in z.files}
    return None


def normalise(values, scale):
    """Map raw activity to 0..1 with one fixed scale for every scene."""
    out = {}
    for k, v in values.items():
        s = (scale or {}).get(k) or 1.0
        out[k] = float(np.clip(v / s, 0.0, 1.0))
    return out


def command(norm):
    """Turn from the DNa02 pair, forward from DNpe017 (upstream BCI mapping)."""
    turn = float(np.clip(norm.get("right", 0.0) - norm.get("left", 0.0), -1, 1))
    forward = float(np.clip(norm.get("forward", 0.0), 0, 1))
    return turn, forward