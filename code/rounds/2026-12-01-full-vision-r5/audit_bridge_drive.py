import numpy as np, json
from pathlib import Path
ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
import sys
sys.path.insert(0, str(ROOT))
from run_hybrid import load_graph
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from flycns.dynamics.hybrid import build_hybrid, LIFParams

g = load_graph(); ens = load_ensemble(); lobe = build_optic_lobe(g, ens, model=0)
h = build_hybrid(g, lobe, LIFParams(), bridge_gain_hz=100)
pre = h.bridge_source; post = h.bridge_target; w = h.bridge_weight
sup = np.array(g.strings["superclass"])[g["neuron_superclass"]]
comp = np.asarray(h.spiking_neuron)
vp_local = np.flatnonzero(sup[comp] == "visual_projection")
side = g["neuron_side"][comp]
print("VP spiking", len(vp_local), "L/R", int((side[vp_local]==1).sum()), int((side[vp_local]==2).sum()))
for cond in ("left_eye", "right_eye", "flash_all", "grey"):
    act = np.load(ROOT / f"graded_{cond}.npy") if (ROOT/ f"graded_{cond}.npy").exists() else None
    print(cond, act.shape if act is not None else None)

# bridge drive per VP neuron, from mean graded activity over frames
grey = np.load(ROOT / "graded_grey.npy").mean(axis=0)
for cond in ("left_eye", "right_eye", "flash_all", "grey"):
    act = np.load(ROOT / f"graded_{cond}.npy").mean(axis=0)
    dev = np.maximum(act - grey, 0.0)
    msg = np.bincount(post, weights=w * dev[pre], minlength=len(comp))
    for s, name in ((1, "L"), (2, "R")):
        idx = vp_local[side[vp_local] == s]
        print(cond, name, "VP drive", round(float(msg[idx].sum()), 3), "mean", round(float(msg[idx].mean()), 4),
              "positive n", int((msg[idx] > 0).sum()))
