"""R5: Doom closed loop with official CAOS eye geometry, 30 effective control tics.

Protocol: 7 lock tics (action forced 0) + 30 control tics. Success = |final heading
error| <= 4 deg. Ideal controller is a positive control only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
OUT = ROOT / "doom_runs"
OUT.mkdir(exist_ok=True)
LOCK = 7
CONTROL = 30


def load_backend():
    from flycns.dynamics.graded import GradedNetwork, GradedReference
    import visual_bridge_r5
    z = np.load(ROOT / "optic_lobe_r5_net.npz", allow_pickle=True)
    net = GradedNetwork(bias=z["bias"], time_const_s=z["tau"], source=z["source"], target=z["target"],
                        weight=z["weight"], input_neuron=z["input_neuron"], input_column=z["input_column"],
                        n_columns=int(z["n_columns"]))
    direction, az, el, side = visual_bridge_r5.load_eye_directions()
    return net, GradedReference(net, 0.005), direction, az, el, side, z["column"]


class NeuralPolicy:
    def __init__(self, gain=0.6, ablation=None):
        self.net, self.engine, self.direction, self.az, self.el, self.side, self.unit_col = load_backend()
        self.gain = gain
        self.ablation = ablation
        self.state = None; self.grey = None
        self.col_az = self.az.copy()

    def reset(self):
        self.state = self.engine.steady_state(1.0, grey=0.5)
        for _ in range(20):
            self.state = self.engine.step(self.state, self.net.column_current(np.full(self.net.n_columns, 0.5)))
        self.grey = self.state.copy()

    def step(self, frame, neural_ms=100):
        import visual_bridge_r5
        cols = visual_bridge_r5.frame_to_columns(frame, self.direction)
        if self.ablation == "black":
            cols[:] = 0.5
        n = max(1, int(round(neural_ms / 5)))
        acc = 0.0
        for _ in range(n):
            self.state = self.engine.step(self.state, self.net.column_current(cols))
            acc += self.state
        dev = acc / n - self.grey
        col = self.unit_col
        sums = np.bincount(col[col >= 0], weights=dev[col >= 0], minlength=self.net.n_columns)
        cnt = np.bincount(col[col >= 0], minlength=self.net.n_columns)
        cmean = sums / np.maximum(cnt, 1)
        if self.ablation == "shuffle":
            cmean = np.random.default_rng(7).permutation(cmean)
        m = cmean > 0.06
        bearing = float((cmean[m] * self.col_az[m]).sum() / cmean[m].sum()) if m.any() else 0.0
        return float(np.clip(-bearing * self.gain, -6, 6)), {"bearing": bearing, "columns": int(m.sum())}


def centroid_policy(frame):
    g = frame.astype(np.float32).mean(axis=2)
    y, x = np.where(g > 170)
    if len(x) == 0:
        return 0.0
    return float(np.clip((x.mean() - 320.0) / 320.0 * 6.0, -6, 6))


def episode(policy, target_deg, seed, gain=0.02, max_turn=6.0):
    from render_panel_r5 import PanelRenderer
    n = PanelRenderer(seed, target_deg)
    if isinstance(policy, NeuralPolicy):
        policy.gain = gain; policy.reset()
    rows = []; frames = []
    for t in range(1, LOCK + CONTROL + 1):
        frame = n.pixels()
        if t % 3 == 0:
            frames.append(frame.copy())
        if t <= LOCK:
            turn = 0.0; info = {}
        elif policy == "ideal":
            x, y, yaw = n.pose()
            err = (math.degrees(math.atan2(336 * math.tan(math.radians(target_deg)) - y, 384 - x)) - yaw + 180) % 360 - 180
            turn = float(np.clip(-err * 0.8, -max_turn, max_turn)); info = {}
        elif policy == "centroid":
            turn = centroid_policy(frame); info = {}
        elif policy == "zero":
            turn = 0.0; info = {}
        else:
            turn, info = policy.step(frame)
        n.act(turn)
        x, y, yaw = n.pose()
        err = (math.degrees(math.atan2(336 * math.tan(math.radians(target_deg)) - y, 384 - x)) - yaw + 180) % 360 - 180
        rows.append({"tic": t, "turn": round(turn, 2), "error_deg": round(err, 2), "x": round(x, 2), "y": round(y, 2)})
    n.close()
    final = rows[-1]["error_deg"]
    return {"target_deg": target_deg, "final_error_deg": final, "success": abs(final) <= 4.0,
            "rows": rows, "frames": frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="neural", choices=["neural", "centroid", "ideal", "zero", "black", "shuffle"])
    ap.add_argument("--targets", default="-18,18")
    ap.add_argument("--gain", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or args.policy
    results = []
    for i, a in enumerate([float(x) for x in args.targets.split(",")]):
        p = NeuralPolicy(gain=args.gain, ablation=args.policy if args.policy in ("black", "shuffle") else None) if args.policy in ("neural", "black", "shuffle") else args.policy
        r = episode(p, a, seed=args.seed + i, gain=args.gain)
        results.append({k: v for k, v in r.items() if k != "frames"})
        if r["frames"]:
            from PIL import Image
            imgs = [Image.fromarray(f).resize((320, 240)) for f in r["frames"]]
            imgs[0].save(OUT / f"{tag}_{a:+.0f}.gif", save_all=True, append_images=imgs[1:], duration=100, loop=0)
    ok = sum(r["success"] for r in results)
    summary = {"policy": args.policy, "gain": args.gain, "successes": ok, "episodes": len(results),
               "success_rate": ok / len(results), "results": results}
    (OUT / f"episode_{tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=1))
    for r in results:
        print(r["target_deg"], r["final_error_deg"], r["success"], flush=True)


if __name__ == "__main__":
    main()




