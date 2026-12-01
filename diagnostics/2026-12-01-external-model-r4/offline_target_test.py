"""Offline: does a target at +18 deg vs -18 deg reach the CNS differently?"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import visual_bridge
from run_hybrid import load_graph
from flycns.dynamics.hybrid import HybridReference, LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from render_panel import frame_for

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
OUT = ROOT / "target_test"
OUT.mkdir(exist_ok=True)





def main():
    az, el = visual_bridge.column_angles()
    frames = {}
    for ty in (112, -112):
        f = frame_for(ty)
        np.save(OUT / f"frame_{ty}.npy", f)
        frames[ty] = visual_bridge.frame_to_columns(f, az, el)
        print(ty, "intensity", float(frames[ty].mean()), float(frames[ty].std()), flush=True)

    graph = load_graph()
    lobe = build_optic_lobe(graph, load_ensemble(), model=0)
    hybrid = build_hybrid(graph, lobe, LIFParams(), bridge_gain_hz=100.0)
    comp = np.asarray(hybrid.spiking_neuron)
    supers = graph.strings["superclass"]
    nsup = graph["neuron_superclass"][comp]
    res = {}
    for ty in (112, -112):
        t0 = time.time()
        intensity = np.repeat(frames[ty][None, :], 20, axis=0)
        run = HybridReference(hybrid, 0.005).run(intensity, seed=0, t_pre_s=1.0, grey=0.5)
        sp = run.spikes.spike_counts()
        by = {s: int(sp[nsup == i].sum()) for i, s in enumerate(supers)}
        named = {}
        types = np.array(graph.strings["type"])[graph["neuron_type"][comp]]
        for name in ("DNp20", "DNa02", "DNp01", "DNg11"):
            idx = np.flatnonzero(np.char.startswith(types.astype(str), name))
            named[name] = int(sp[idx].sum())
        side = graph["neuron_side"][comp]
        sides = {}
        for k in ("visual_projection", "descending_neuron", "vnc_motor"):
            i = supers.index(k)
            sides[k] = {"left": int(sp[(nsup == i) & (side == 1)].sum()),
                        "right": int(sp[(nsup == i) & (side == 2)].sum())}
        res[str(ty)] = {"wall_s": round(time.time() - t0, 1), "total": int(sp.sum()),
                        "side_spikes": sides,
                        "by_superclass": {k: by[k] for k in ("visual_projection", "descending_neuron",
                                                             "vnc_motor", "cb_intrinsic")},
                        "named": named}
        print(ty, res[str(ty)], flush=True)
    (OUT / "target_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()



