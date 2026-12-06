"""Doom <-> CAOS graded optic lobe loop.

Backend A: the real MaleCNS graded optic lobes (101,219 units, 9.05 M connections),
flyvis network 000's transferred parameters. The readout is a declared engineering
population readout: the difference between the summed deviation of left-field and
right-field columnar units. It is not a biological motor readout.

Backend B (control): image-centroid policy, to show the task is reachable in this
protocol without the connectome (positive control only).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import visual_bridge
from render_panel import PanelRenderer, pack_wad
from flycns.dynamics.graded import GradedNetwork, GradedReference
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from run_hybrid import load_graph

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
OUT = ROOT / "doom_runs"
OUT.mkdir(exist_ok=True)
DEAD = 7
HORIZON = 14


class GradedBackend:
    def __init__(self):
        z = np.load(ROOT / "optic_lobe_net.npz", allow_pickle=True)
        self.net = GradedNetwork(bias=z["bias"], time_const_s=z["tau"], source=z["source"], target=z["target"],
                                 weight=z["weight"], input_neuron=z["input_neuron"],
                                 input_column=z["input_column"], n_columns=int(z["n_columns"]))
        self.engine = GradedReference(self.net, 0.005)
        self.column = z["column"]
        self.side = np.load(ROOT / "r4_lite_graph.npz")["column_side"]
        self.az, self.el = visual_bridge.column_angles()
        self.col_az = np.zeros(self.net.n_columns)
        # column azimuth from the bridge: average of units in that column that have one
        for c in range(self.net.n_columns):
            u = np.flatnonzero(self.column == c)
            if len(u) and c < self.net.n_columns and u[0] < len(self.az):
                self.col_az[c] = self.az[u[0]] if self.az[u[0]] != 0 else self.col_az[c]
        self.state = None
        self.grey = None

    def reset(self, seed=0):
        self.state = self.engine.steady_state(1.0, grey=0.5)
        grey_cols = np.full(self.net.n_columns, 0.5)
        self.grey = np.zeros(self.net.n)
        for _ in range(20):
            self.state = self.engine.step(self.state, self.net.column_current(grey_cols))
        self.grey = self.state.copy()

    def step(self, frame, neural_ms=100):
        cols = visual_bridge.frame_to_columns(frame, self.az, self.el)
        n = max(1, int(round(neural_ms / 5)))
        acts = []
        for _ in range(n):
            self.state = self.engine.step(self.state, self.net.column_current(cols))
            acts.append(self.state.copy())
        act = np.mean(acts, axis=0)
        dev = act - self.grey
        left_cols = (self.col_az > 0) & (self.side == 1)
        right_cols = (self.col_az < 0) & (self.side == 2)
        unit_left = np.isin(self.column, np.flatnonzero(left_cols))
        unit_right = np.isin(self.column, np.flatnonzero(right_cols))
        return float(dev[unit_left].sum() - dev[unit_right].sum()), {"left": float(dev[unit_left].sum()),
                                                                     "right": float(dev[unit_right].sum())}


def centroid_policy(frame):
    g = frame.mean(axis=2)
    y, x = np.where(g > 170)
    if len(x) == 0:
        return 0.0
    # target bright pixels; map screen x to bearing, turn toward it
    cx = x.mean()
    return float(np.clip((cx - 320.0) / 320.0 * 6.0, -6, 6))


def episode(policy, target_y, seed):
    path = ROOT / ("left_panel.wad" if target_y > 0 else "right_panel.wad")
    if not path.exists():
        pack_wad(path, target_y)
    n = PanelRenderer(seed, target_y)
    backend = GradedBackend(); backend.reset()
    rows = []
    for t in range(1, HORIZON + 1):
        frame = n.pixels()
        if policy == "neural":
            score, detail = backend.step(frame, 100)
            turn = 0.0 if t <= DEAD else float(np.clip(score * 0.02, -6, 6))
        else:
            turn = 0.0 if t <= DEAD else centroid_policy(frame)
        n.act(turn)
        g = n.game
        x = float(g.get_game_variable(__import__("vizdoom").GameVariable.POSITION_X))
        y = float(g.get_game_variable(__import__("vizdoom").GameVariable.POSITION_Y))
        yaw = float(g.get_game_variable(__import__("vizdoom").GameVariable.ANGLE))
        err = (math.degrees(math.atan2(target_y - y, 384 - x)) - yaw + 180) % 360 - 180
        rows.append({"tic": t, "turn": round(turn, 2), "error_deg": round(err, 2)})
    n.close()
    final = rows[-1]["error_deg"]
    return {"policy": policy, "target_y": target_y, "final_error_deg": final,
            "success": abs(final) <= 4.0, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["neural", "centroid"], default="neural")
    ap.add_argument("--targets", default="112,-112")
    args = ap.parse_args()
    out = []
    for ty in [int(x) for x in args.targets.split(",")]:
        out.append(episode(args.policy, ty, seed=8101 + (1 if ty > 0 else 0)))
        print(out[-1]["policy"], ty, out[-1]["final_error_deg"], out[-1]["success"], flush=True)
    (OUT / f"episode_{args.policy}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()



