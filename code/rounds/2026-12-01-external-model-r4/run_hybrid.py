"""E2 whole-CNS run: graded optic lobes + published spiking LIF, through CAOS's bridge."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.feather as f

from flycns.compiled import Compiled
from flycns.dynamics.hybrid import HybridReference, LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
OUT = ROOT / "hybrid_runs"
OUT.mkdir(exist_ok=True)


def load_graph():
    z = np.load(ROOT / "r4_lite_graph.npz")
    g = np.load(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")
    ids = z["neuron_body_id"]
    ann = f.read_table(Path(r"D:\fly\doomfly\connectome_data\malecns_v1\annotations.feather"),
                       columns=["bodyId", "type"]).to_pandas().drop_duplicates("bodyId").set_index("bodyId").reindex(ids)
    neu = f.read_table(Path(r"D:\fly\doomfly\connectome_data\malecns_v1\normalized\neurons.feather"),
                       columns=["source_id", "cell_type"]).to_pandas().drop_duplicates("source_id").set_index("source_id").reindex(ids)
    cell_type = ann["type"].astype(object).where(ann["type"].notna(), neu["cell_type"]).fillna("unknown")
    types = sorted(set(cell_type))
    supers = sorted(set(g["superclass"].astype(str)))
    manifest = {"strings": {"type": types, "superclass": supers,
                            "side": ["unknown", "left", "right", "midline"],
                            "column_kind": ["unknown", "pale", "yellow", "dorsal_rim"],
                            "partition": ["optic_lobe_left", "optic_lobe_right", "central_brain", "nerve_cord"]},
                "counts": {}}
    return Compiled(directory=ROOT, manifest=manifest, arrays={k: z[k] for k in z.files})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--condition", default="flash_all")
    ap.add_argument("--bridge", type=float, default=100.0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or f"{args.condition}_{args.frames}f_b{int(args.bridge)}"

    graph = load_graph()
    ensemble = load_ensemble()
    lobe = build_optic_lobe(graph, ensemble, model=0)
    hybrid = build_hybrid(graph, lobe, LIFParams(), bridge_gain_hz=args.bridge)
    col_side = graph["column_side"]
    n_cols = len(col_side)
    frames = {
        "grey": np.full(n_cols, 0.5),
        "flash_all": np.full(n_cols, 1.0),
        "left_eye": np.where(col_side == 1, 1.0, 0.5),
        "right_eye": np.where(col_side == 2, 1.0, 0.5),
        "dark": np.zeros(n_cols),
    }
    intensity = np.repeat(frames[args.condition][None, :], args.frames, axis=0)

    t0 = time.time()
    run = HybridReference(hybrid, 0.005).run(intensity, seed=0, t_pre_s=1.0, grey=0.5)
    elapsed = time.time() - t0
    spikes = np.asarray(run.spikes.spike_counts())
    print("spike array", spikes.shape, "total", int(spikes.sum()), "seconds", round(elapsed, 1), flush=True)

    superclass = graph.strings["superclass"]
    neuron_superclass = graph["neuron_superclass"]
    comp = np.asarray(hybrid.spiking_neuron)
    counts = {}
    for i, s in enumerate(superclass):
        counts[s] = int(spikes[neuron_superclass[comp] == i].sum())
    per = {k: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}
    # named readouts
    ids = graph["neuron_body_id"]
    names = graph.strings["type"]
    ntype = graph["neuron_type"]
    named = {}
    for name in ("DNp20", "DNa02", "DNg11", "DNp01", "LC10", "MN9", "AOTU019", "AOTU025"):
        idx = np.flatnonzero(np.array(names)[ntype[comp]].astype(str) == name)
        np.save(OUT / f"{tag}_{name}_idx.npy", idx)
        named[name] = {"n": int(len(idx)), "spikes": int(spikes[idx].sum()) if len(idx) else 0}
    # type names by test: cell types may have suffixes such as LC10a
    for name in ("DNp20", "DNa02", "MN9"):
        idx = np.array([i for i, t in enumerate(ntype[comp]) if names[int(t)].startswith(name)])
        named[name + "_prefix"] = {"n": int(len(idx)), "spikes": int(spikes[idx].sum())}
    out = {"condition": args.condition, "frames": args.frames, "bridge_gain_hz": args.bridge,
           "wall_s": round(elapsed, 1), "total_spikes": int(spikes.sum()),
           "by_superclass": per, "named": named,
           "graded_units": hybrid.report.get("graded_units"), "spiking_neurons": hybrid.report.get("spiking_neurons")}
    (OUT / f"{tag}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / f"{tag}_spikes.npz", spikes=spikes.astype(np.uint16))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()


