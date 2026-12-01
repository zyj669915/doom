"""E2-stage visual run: the real MaleCNS graded optic lobes under four light conditions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from flycns.dynamics.graded import GradedNetwork, GradedReference

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
DT = 0.005


def main():
    z = np.load(ROOT / "optic_lobe_net.npz", allow_pickle=True)
    net = GradedNetwork(bias=z["bias"], time_const_s=z["tau"], source=z["source"], target=z["target"],
                        weight=z["weight"], input_neuron=z["input_neuron"], input_column=z["input_column"],
                        n_columns=int(z["n_columns"]))
    classes = np.array([str(x) for x in z["classes"]], dtype=object)
    unit_class = z["unit_class"]
    column = z["column"]
    column_side = np.load(ROOT / "r4_lite_graph.npz")["column_side"]
    n_cols = net.n_columns
    engine = GradedReference(net, DT)
    steady = engine.steady_state(2.0, grey=0.5)
    print("steady", float(np.nanmin(steady)), float(np.nanmax(steady)), flush=True)

    conds = {
        "grey": np.full(n_cols, 0.5),
        "flash_all": np.full(n_cols, 1.0),
        "left_eye": np.where(column_side == 1, 1.0, 0.5),
        "right_eye": np.where(column_side == 2, 1.0, 0.5),
        "dark": np.zeros(n_cols),
    }
    results = {}
    for name, frame in conds.items():
        _, act = engine.run(np.repeat(frame[None, :], 60, axis=0), initial=steady)
        # baseline-corrected peak per unit
        resp = act - steady[None, :]
        ptp = np.ptp(resp, axis=0)
        results[name] = {
            "mean": round(float(act.mean()), 4), "max": round(float(act.max()), 4),
            "min": round(float(act.min()), 4), "active_units": int((ptp > 0.2).sum()),
            "peak_abs": round(float(np.abs(resp).max()), 4),
            "finite": bool(np.isfinite(act).all()),
            "saturation_fraction": round(float((np.abs(act) > 20).mean()), 4),
        }
        np.save(ROOT / f"graded_{name}.npy", act.astype(np.float32))
        print(name, results[name], flush=True)

    by_class = {}
    for c in ("R1-R6", "L1", "L2", "L3", "Mi1", "T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d", "CT1(M10)"):
        if c not in classes:
            continue
        idx = np.flatnonzero(unit_class == list(classes).index(c))
        if len(idx) == 0:
            continue
        left = np.load(ROOT / "graded_left_eye.npy")[:, idx]
        right = np.load(ROOT / "graded_right_eye.npy")[:, idx]
        by_class[c] = {"units": int(len(idx)),
                       "left_mean": round(float(left.mean()), 3), "right_mean": round(float(right.mean()), 3),
                       "left_active": int((np.ptp(left, 0) > 0.2).sum()),
                       "right_active": int((np.ptp(right, 0) > 0.2).sum())}
    out = {"conditions": results, "by_class_left_vs_right": by_class,
           "units": int(net.n), "columns": int(n_cols), "dt_s": DT}
    (ROOT / "graded_visual_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
