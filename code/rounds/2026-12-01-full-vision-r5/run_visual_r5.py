"""R5: visual function on the official compiled MaleCNS (graded optic lobe)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from flycns.compiled import read_compiled
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from flycns.dynamics.graded import GradedReference

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
OUT = ROOT / "visual_runs"
OUT.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--conditions", default="grey,flash_all,left_eye,right_eye,dark")
    ap.add_argument("--tag", default="official")
    args = ap.parse_args()
    g = read_compiled(ROOT / "compiled")
    ens = load_ensemble()
    t0 = time.time()
    lobe = build_optic_lobe(g, ens, model=0)
    print("lobe", lobe.network.n, "edges", len(lobe.network.source), "sec", round(time.time() - t0, 1), flush=True)
    (ROOT / "optic_lobe_r5_report.json").write_text(json.dumps(lobe.report, indent=1), encoding="utf-8")
    np.savez_compressed(ROOT / "optic_lobe_r5_net.npz", bias=lobe.network.bias, tau=lobe.network.time_const_s,
                        source=lobe.network.source, target=lobe.network.target, weight=lobe.network.weight,
                        input_neuron=lobe.network.input_neuron, input_column=lobe.network.input_column,
                        n_columns=lobe.network.n_columns, neuron=lobe.neuron, unit_class=lobe.unit_class,
                        classes=np.array(lobe.classes, dtype=object), column=lobe.column, stand_in=lobe.stand_in)
    net = lobe.network
    n_cols = net.n_columns
    sides = g["column_side"]
    frames = {"grey": np.full(n_cols, 0.5), "flash_all": np.full(n_cols, 1.0),
              "left_eye": np.where(sides == 1, 1.0, 0.5), "right_eye": np.where(sides == 2, 1.0, 0.5),
              "dark": np.zeros(n_cols)}
    engine = GradedReference(net, 0.005)
    state = engine.steady_state(1.0, grey=0.5)
    for _ in range(20):
        state = engine.step(state, net.column_current(np.full(n_cols, 0.5)))
    grey_state = state.copy()
    classes = np.array(lobe.classes, dtype=object)
    uc = lobe.unit_class
    report = {"lobe": lobe.report, "frames": args.frames}
    for cond in args.conditions.split(","):
        t0 = time.time()
        acts = []
        st = state.copy()
        for _ in range(args.frames):
            st = engine.step(st, net.column_current(frames[cond]))
            acts.append(st.copy())
        act = np.mean(acts, axis=0); dev = act - grey_state
        np.save(OUT / f"{args.tag}_{cond}_activity.npy", act.astype(np.float32))
        per_class = {}
        for name in ("R1-R6", "R7", "R8", "L1", "L2", "T4a", "T4b", "T5a", "T5b", "T5c", "T5d"):
            idx = np.flatnonzero(classes[uc] == name)
            if len(idx):
                per_class[name] = {"n": int(len(idx)), "mean_dev": float(dev[idx].mean()),
                                   "active": int((dev[idx] > 0.2).sum())}
        report[cond] = {"mean": float(act.mean()), "max": float(act.max()), "min": float(act.min()),
                        "units_active": int((np.abs(dev) > 0.2).sum()), "finite": bool(np.all(np.isfinite(act))),
                        "saturated_gt20": int((act > 20).sum()), "wall_s": round(time.time() - t0, 1),
                        "by_class": per_class,
                        "left_units_active": int(((np.abs(dev) > 0.2) & (sides[lobe.column] == 1)).sum()) if True else 0}
        print(cond, report[cond]["units_active"], round(time.time() - t0, 1), flush=True)
    (OUT / f"{args.tag}_visual_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
