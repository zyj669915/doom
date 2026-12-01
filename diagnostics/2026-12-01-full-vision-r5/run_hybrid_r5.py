"""R5 E2 on the official compiled graph: graded lobes + published LIF."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from flycns.compiled import read_compiled
from flycns.dynamics.hybrid import build_hybrid, HybridReference, LIFParams
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5")
OUT = ROOT / "hybrid_runs"
OUT.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--condition", default="flash_all")
    ap.add_argument("--bridge", type=float, default=100.0)
    ap.add_argument("--tag", default="official")
    args = ap.parse_args()
    g = read_compiled(ROOT / "compiled")
    ens = load_ensemble()
    t0 = time.time()
    lobe = build_optic_lobe(g, ens, model=0)
    hybrid = build_hybrid(g, lobe, LIFParams(), bridge_gain_hz=args.bridge)
    print("hybrid", hybrid.report, round(time.time() - t0, 1), flush=True)
    sides = g["column_side"]
    frames = {"grey": np.full(len(sides), 0.5), "flash_all": np.full(len(sides), 1.0),
              "left_eye": np.where(sides == 1, 1.0, 0.5), "right_eye": np.where(sides == 2, 1.0, 0.5),
              "dark": np.zeros(len(sides))}
    intensity = np.repeat(frames[args.condition][None], args.frames, axis=0)
    t0 = time.time()
    run_ = HybridReference(hybrid, 0.005).run(intensity, seed=0, t_pre_s=1.0, grey=0.5)
    secs = time.time() - t0
    spikes = np.asarray(run_.spikes.spike_counts())
    comp = np.asarray(hybrid.spiking_neuron)
    codes = g["neuron_superclass"][comp].astype(np.int64)
    names = list(g.strings["superclass"])
    by_sup = {}
    for code in np.unique(codes):
        by_sup[str(names[int(code)])] = int(spikes[codes == code].sum())
    vp = np.flatnonzero(codes == names.index("visual_projection"))
    vside = g["neuron_side"][comp[vp]]
    res = {"condition": args.condition, "frames": args.frames, "bridge": args.bridge,
           "wall_s": round(secs, 1), "total_spikes": int(spikes.sum()), "by_superclass": by_sup,
           "vp_left": int(spikes[vp][vside == 1].sum()), "vp_right": int(spikes[vp][vside == 2].sum()),
           "vp_neurons": int(len(vp))}
    (OUT / f"{args.tag}_{args.condition}_{args.frames}f.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / f"{args.tag}_{args.condition}_{args.frames}f_spikes.npz", spikes=spikes.astype(np.uint16))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
