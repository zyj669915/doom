"""Calibrate the column-resolved graded readout on development angles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
OUT = ROOT / "calibration"


def main():
    import visual_bridge_r5
    from render_panel_r5 import PanelRenderer
    from flycns.dynamics.graded import GradedNetwork, GradedReference
    z = np.load(ROOT / "optic_lobe_r5_net.npz", allow_pickle=True)
    net = GradedNetwork(bias=z["bias"], time_const_s=z["tau"], source=z["source"], target=z["target"],
                        weight=z["weight"], input_neuron=z["input_neuron"], input_column=z["input_column"],
                        n_columns=int(z["n_columns"]))
    eng = GradedReference(net, 0.005)
    direction, az, el, side = visual_bridge_r5.load_eye_directions()
    st = eng.steady_state(1.0, grey=0.5)
    for _ in range(20):
        st = eng.step(st, net.column_current(np.full(net.n_columns, 0.5)))
    grey = st.copy()
    col = z["column"]
    ncol = net.n_columns
    col_az = np.zeros(ncol); col_side = np.zeros(ncol); col_count = np.bincount(col[col >= 0], minlength=ncol)
    col_az = az.copy(); col_side = side.copy()
    usable = (col_count > 0) & (np.abs(col_az) <= 70)
    OUT.mkdir(exist_ok=True)
    res = []
    for a in (-30, -15, 0, 15, 30):
        n = PanelRenderer(9001, a)
        frame = n.pixels(); n.close()
        cols = visual_bridge_r5.frame_to_columns(frame, direction)
        acc = 0.0
        for _ in range(20):
            st = eng.step(st, net.column_current(cols)); acc += st
        dev = acc / 20 - grey
        sums = np.bincount(col[col >= 0], weights=dev[col >= 0], minlength=ncol)
        cmean = np.where(col_count > 0, sums / np.maximum(col_count, 1), 0.0)
        pos = np.maximum(cmean, 0) * usable
        centroid = float((pos * col_az).sum() / max(pos.sum(), 1e-9))
        left = float(pos[col_side == 1].sum()); right = float(pos[col_side == 2].sum())
        res.append({"angle": a, "centroid_deg": centroid, "left_mass": left, "right_mass": right,
                    "score_lr": left - right})
        print(a, round(centroid, 2), round(left, 3), round(right, 3), flush=True)
    (OUT / "readout_calibration.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()


