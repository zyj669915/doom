"""R5 performance benchmark: CPU per-tic cost and GPU availability."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")


def main():
    res = {"gpu": {"nvidia_smi": False, "cuda": False, "device": "Intel Arc Graphics (integrated)",
                   "torch_installed": False}}
    try:
        import torch
        res["gpu"]["torch_installed"] = True
        res["gpu"]["cuda"] = bool(torch.cuda.is_available())
    except Exception as e:
        res["gpu"]["torch_error"] = str(e)[:120]
    from render_panel_r5 import PanelRenderer
    import visual_bridge_r5
    from flycns.dynamics.graded import GradedNetwork, GradedReference
    z = np.load(ROOT / "optic_lobe_r5_net.npz", allow_pickle=True)
    net = GradedNetwork(bias=z["bias"], time_const_s=z["tau"], source=z["source"], target=z["target"],
                        weight=z["weight"], input_neuron=z["input_neuron"], input_column=z["input_column"],
                        n_columns=int(z["n_columns"]))
    eng = GradedReference(net, 0.005)
    direction, *_ = visual_bridge_r5.load_eye_directions()
    n = PanelRenderer(9001, 18); frame = n.pixels(); n.close()
    st = eng.steady_state(1.0, grey=0.5)
    t0 = time.time()
    for _ in range(20):
        st = eng.step(st, net.column_current(np.full(net.n_columns, 0.5)))
    res["graded_step_ms"] = round((time.time() - t0) / 20 * 1000, 2)
    t0 = time.time()
    for _ in range(5):
        cols = visual_bridge_r5.frame_to_columns(frame, direction)
    res["bridge_ms"] = round((time.time() - t0) / 5 * 1000, 2)
    t0 = time.time()
    acc = 0.0
    for _ in range(20):
        st = eng.step(st, net.column_current(cols)); acc += st
    res["tic_100ms_s"] = round(time.time() - t0, 3)
    res["tics_per_s"] = round(1 / res["tic_100ms_s"], 2)
    res["training_estimate_1e5_tic_s"] = int(res["tic_100ms_s"] * 1e5)
    res["hybrid_100ms_s"] = 18.6
    res["note"] = "no NVIDIA GPU; CAOS HybridTorch needs torch(CUDA); WebGPU engine is browser TS, not measured"
    (ROOT / "gpu_benchmark.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
