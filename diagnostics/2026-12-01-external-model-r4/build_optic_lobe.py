"""Build the CAOS graded optic lobes on the real MaleCNS wiring (E2 input stage)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from flycns.compiled import Compiled
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")


def load_lite():
    return np.load(ROOT / "r4_lite_graph.npz")


def main():
    z = load_lite()
    meta = json.loads((ROOT / "r4_lite_graph.json").read_text(encoding="utf-8"))
    # rebuild the two string tables exactly as build_lite_graph.py did
    import pyarrow.feather as f
    ids = z["neuron_body_id"]
    ann = f.read_table(Path(r"D:\fly\doomfly\connectome_data\malecns_v1\annotations.feather"),
                       columns=["bodyId", "type"]).to_pandas().drop_duplicates("bodyId").set_index("bodyId").reindex(ids)
    neu = f.read_table(Path(r"D:\fly\doomfly\connectome_data\malecns_v1\normalized\neurons.feather"),
                       columns=["source_id", "cell_type", "superclass"]).to_pandas().drop_duplicates("source_id").set_index("source_id").reindex(ids)
    cell_type = ann["type"].astype(object).where(ann["type"].notna(), neu["cell_type"]).fillna("unknown")
    types = sorted(set(cell_type))
    g = np.load(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")
    supers = sorted(set(g["superclass"].astype(str)))
    manifest = {"strings": {"type": types, "superclass": supers,
                            "side": ["unknown", "left", "right", "midline"],
                            "column_kind": ["unknown", "pale", "yellow", "dorsal_rim"],
                            "partition": ["optic_lobe_left", "optic_lobe_right", "central_brain", "nerve_cord"]},
                "counts": {}}
    arrays = {k: z[k] for k in z.files}
    graph = Compiled(directory=ROOT, manifest=manifest, arrays=arrays)

    ensemble = load_ensemble()
    t0 = time.time()
    lobe = build_optic_lobe(graph, ensemble, model=0)
    elapsed = time.time() - t0
    out = {"build_seconds": round(elapsed, 1), **lobe.report}
    (ROOT / "optic_lobe_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    np.savez_compressed(ROOT / "optic_lobe_net.npz",
                        bias=lobe.network.bias, tau=lobe.network.time_const_s,
                        source=lobe.network.source, target=lobe.network.target,
                        weight=lobe.network.weight,
                        input_neuron=lobe.network.input_neuron, input_column=lobe.network.input_column,
                        n_columns=lobe.network.n_columns,
                        neuron=lobe.neuron, unit_class=lobe.unit_class, classes=np.array(lobe.classes, dtype=object),
                        column=lobe.column, stand_in=lobe.stand_in)


if __name__ == "__main__":
    main()
