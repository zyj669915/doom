"""Build a CAOS-compatible Compiled object from the existing doomfly MaleCNS assets.

The official compiler needs the 13 GB synapse-point table (for synapse centroids and
column geometry). The existing assets already hold the compiled edge list, body IDs,
cell types, soma sides, and the release's optic-lobe hex coordinates, so we can build
the arrays CAOS actually reads for the graded optic lobe and the LIF CNS, with the
field provenance stated per array. This is not the official compiled release and is
never labelled as one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as f

ROOT = Path(r"D:\doom\diagnostics\2026-12-01-external-model-r4")
GRAPH = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")
ANN = Path(r"D:\fly\doomfly\connectome_data\malecns_v1\annotations.feather")
NEURONS = Path(r"D:\fly\doomfly\connectome_data\malecns_v1\normalized\neurons.feather")
W_SCALE = 0.275  # doomfly stores signed counts * 0.275; CAOS stores raw counts + sign


def main():
    z = np.load(GRAPH)
    ids = z["ids"]
    n = len(ids)
    ptr = z["ptr"].astype(np.int64)
    post = z["post"].astype(np.int64)
    w = z["weight"].astype(np.float64)
    edges = len(w)
    count_syn = np.rint(np.abs(w) / W_SCALE)

    ann = f.read_table(ANN, columns=["bodyId", "assignedOlHex1", "assignedOlHex2", "somaSide",
                                     "rootSide", "type", "somaLocation"]).to_pandas()
    ann = ann.drop_duplicates("bodyId").set_index("bodyId").reindex(ids)
    neu = f.read_table(NEURONS, columns=["source_id", "cell_type", "neurotransmitter", "superclass"]).to_pandas()
    neu = neu.drop_duplicates("source_id").set_index("source_id").reindex(ids)

    cell_type = ann["type"].astype(object).where(ann["type"].notna(), neu["cell_type"]).fillna("unknown")
    types = sorted(set(cell_type))
    type_index = {t: i for i, t in enumerate(types)}
    neuron_type = np.array([type_index[t] for t in cell_type], dtype=np.uint32)

    sup = z["superclass"].astype(str)
    supers = sorted(set(sup))
    sup_index = {s: i for i, s in enumerate(supers)}
    neuron_superclass = np.array([sup_index[s] for s in sup], dtype=np.uint8)

    side_names = ["unknown", "left", "right", "midline"]
    side_of = {"L": 1, "R": 2, "M": 3}
    side = ann["somaSide"].map(side_of).fillna(0).astype(np.uint8).to_numpy().copy()
    missing = side == 0
    root = ann["rootSide"].map(side_of)
    side[missing] = root.fillna(0).astype(np.uint8).to_numpy()[missing]

    # columns: (side, hex1, hex2) -> index, from the release's assigned optic-lobe hexagons
    h1 = ann["assignedOlHex1"].to_numpy()
    h2 = ann["assignedOlHex2"].to_numpy()
    has_hex = np.isfinite(h1) & np.isfinite(h2)
    col_key = {}
    col_side, col_hex = [], []
    neuron_column = np.full(n, -1, dtype=np.int32)
    for i in np.flatnonzero(has_hex):
        s = int(side[i])
        if s not in (1, 2):
            continue
        key = (s, int(h1[i]), int(h2[i]))
        idx = col_key.get(key)
        if idx is None:
            idx = len(col_side)
            col_key[key] = idx
            col_side.append(s)
            col_hex.append((int(h1[i]), int(h2[i])))
        neuron_column[i] = idx
    column_side = np.array(col_side, dtype=np.uint8)
    column_hex = np.array(col_hex, dtype=np.int16)
    column_kind = np.zeros(len(col_side), dtype=np.uint8)

    # photoreceptors carry no hex in the release: assign each to the column that receives most of its synapses
    retina = np.asarray(z["retina"], dtype=np.int64)
    for i in retina:
        lo, hi = ptr[i], ptr[i + 1]
        cols = neuron_column[post[lo:hi]]
        cols = cols[cols >= 0]
        if len(cols) == 0:
            continue
        counts = np.bincount(cols, weights=count_syn[lo:hi][neuron_column[post[lo:hi]] >= 0])
        neuron_column[i] = int(np.argmax(counts))

    nt = neu["neurotransmitter"].fillna("unclear").astype(str).to_numpy()
    sign_map = {"acetylcholine": 1, "dopamine": 1, "octopamine": 1, "serotonin": 1,
                "gaba": -1, "glutamate": -1, "histamine": -1, "unclear": 0}
    neuron_sign = np.array([sign_map.get(x, 0) for x in nt], dtype=np.int8)

    count = np.rint(np.abs(w) / W_SCALE)
    assert np.allclose(np.abs(w), count * W_SCALE, atol=0.6), "weight scale mismatch"
    assert count.max() < 65535, count.max()
    csr_count = count.astype(np.uint16)

    pos = np.full((n, 3), np.nan, dtype=np.float32)
    soma = np.array([x if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 3 else [np.nan] * 3
                     for x in ann["somaLocation"].to_numpy()], dtype=np.float64)
    pos[:] = (soma * 0.008).astype(np.float32)  # release voxels are 8 nm
    neuron_position_source = np.where(np.isfinite(pos[:, 0]), 1, 0).astype(np.uint8)

    arrays = {
        "neuron_body_id": ids.astype(np.int64),
        "neuron_type": neuron_type,
        "neuron_class": np.zeros(n, dtype=np.uint32),
        "neuron_superclass": neuron_superclass,
        "neuron_side": side,
        "neuron_partition": np.zeros(n, dtype=np.uint8),
        "neuron_nt": np.zeros(n, dtype=np.uint8),
        "neuron_nt_source": np.zeros(n, dtype=np.uint8),
        "neuron_sign": neuron_sign,
        "neuron_position_um": pos,
        "neuron_position_source": neuron_position_source,
        "neuron_column": neuron_column,
        "csr_indptr": ptr,
        "csr_indices": post.astype(np.int32),
        "csr_count": csr_count,
        "column_side": column_side,
        "column_hex": column_hex,
        "column_kind": column_kind,
    }
    out = ROOT / "r4_lite_graph.npz"
    np.savez_compressed(out, **arrays)
    strings = {"type": types, "class": ["none"], "superclass": supers, "side": side_names,
               "partition": ["optic_lobe_left", "optic_lobe_right", "central_brain", "nerve_cord"],
               "transmitter": ["none"], "position_source": ["none", "soma"],
               "column_kind": ["unknown", "pale", "yellow", "dorsal_rim"]}
    summary = {
        "source_note": "built from doomfly graph.npz + release annotations, NOT the official compiled release",
        "neurons": int(n), "edges": int(edges), "synapses": int(count.sum()),
        "sign_counts": {k: int((neuron_sign == v).sum()) for k, v in
                        (("exc", 1), ("inh", -1), ("none", 0))},
        "columns": int(len(column_side)), "columns_left": int((column_side == 1).sum()),
        "columns_right": int((column_side == 2).sum()),
        "neurons_with_column": int((neuron_column >= 0).sum()),
        "neurons_with_soma": int((neuron_position_source == 1).sum()),
        "types": int(len(types)), "superclasses": int(len(supers)),
        "weight_scale": W_SCALE, "count_max": int(csr_count.max()),
        "missing_annotation_type": int(ann["type"].isna().sum()),
        "arrays": str(out),
    }
    (ROOT / "r4_lite_graph.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
