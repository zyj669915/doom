"""Read-only MaleCNS asset checks, with bounded blocks for edge statistics."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.feather as feather
from pyarrow import memory_map, ipc

MAIN = Path(r"D:\doom")
VENDOR = Path(r"D:\fly\doomfly")
UPSTREAM = Path(r"D:\doomfly")
SNAPSHOT = Path(r"D:\fly\brain-snapshot\v0-original\malecns_v1")
DATA = VENDOR / "connectome_data/malecns_v1"
RUNTIME = VENDOR / "outputs/doom/malecns_v1"
sys.path.insert(0, str(VENDOR))
from doom.transmitters import transmitter_signs


def digest(path, check_limits):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024**2):
            h.update(chunk)
            check_limits()
    st = path.stat()
    return {"bytes": st.st_size, "sha256": h.hexdigest(), "links": st.st_nlink,
            "file_id": st.st_ino, "device": st.st_dev}


def identities(path):
    st = path.stat()
    return {"bytes": st.st_size, "links": st.st_nlink,
            "file_id": st.st_ino, "device": st.st_dev}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(output, check_limits):
    expected = read_json(SNAPSHOT / "source.lock.json")
    historical = read_json(UPSTREAM / "outputs/doom/audit/data-integrity.json")
    paths = [RUNTIME / "graph.npz", RUNTIME / "manifest.json",
             MAIN / "data-reference/manifest.json", UPSTREAM / "outputs/doom/malecns_v1/manifest.json",
             DATA / "normalized/neurons.feather", DATA / "normalized/report.json",
             DATA / "source.lock.json", SNAPSHOT / "source.lock.json"]
    paths += [root / name for root in (DATA, SNAPSHOT)
              for name in ("annotations.feather", "neurotransmitters.feather")]
    fingerprints = {str(p): digest(p, check_limits) for p in paths}
    for root in (DATA, SNAPSHOT):
        p = root / "edges.feather"
        fingerprints[str(p)] = identities(p) | {"expected_sha256": expected[p.name]["sha256"],
                                               "sha256_status": "not recomputed"}
    manifest = read_json(RUNTIME / "manifest.json")
    nodes = feather.read_table(DATA / "normalized/neurons.feather",
                               columns=["source_id", "cell_type", "superclass", "neurotransmitter"],
                               memory_map=True).to_pandas()
    annotation = feather.read_table(DATA / "annotations.feather", memory_map=True)
    ann_fields = [(f.name, str(f.type)) for f in annotation.schema]
    ann = annotation.select(["bodyId", "type", "somaSide", "rootSide", "assignedOlHex1",
                             "assignedOlHex2"]).to_pandas().set_index("bodyId").loc[nodes.source_id]
    nt_table = feather.read_table(DATA / "neurotransmitters.feather", memory_map=True)
    nt_fields = [(f.name, str(f.type)) for f in nt_table.schema]
    nt_non_null = {name: len(nt_table) - nt_table[name].null_count for name in nt_table.column_names}
    nt = nt_table.select(["body", "consensus_nt"]).to_pandas().set_index("body")
    joined = nt.reindex(nodes.source_id).consensus_nt.fillna("").to_numpy()
    exact_nt = np.array_equal(joined, nodes.neurotransmitter.fillna("").to_numpy())
    signs, uncertain = transmitter_signs(nodes.neurotransmitter)
    classes = nodes.superclass.fillna("unassigned").astype(str).to_numpy()
    types = nodes.cell_type.fillna("").astype(str).to_numpy()
    with np.load(RUNTIME / "graph.npz", allow_pickle=False) as graph:
        ids, ptr, post, weight = (graph[k] for k in ("ids", "ptr", "post", "weight"))
        retina, uv, hexes = (graph[k] for k in ("retina", "uv", "hexes"))
        graph_sc = graph["superclass"]
        lamina, sugar = graph["lamina"], graph["sugar"]
        confidence = graph["confidence"]
    id_match = bool(np.array_equal(ids, nodes.source_id.to_numpy()))
    class_match = bool(np.array_equal(graph_sc, classes))
    out_degree = np.diff(ptr)
    index = {label: i for i, label in enumerate(sorted(set(classes)))}
    group_labels = list(index)
    group = np.array([index[k] for k in classes], dtype=np.int32)
    width = len(index)
    n_bins = width ** 2
    group_stats = np.zeros((5, n_bins), dtype=np.int64)
    # W weights are metric-specific, so aggregate raw contact numbers and convert
    # to the declared 0.275 mV/contact equivalents in the serialized table.
    totals = {"contacts": 0, "self_edges": 0, "single_contact_edges": 0,
              "unknown_edges": 0, "unknown_contacts": 0, "sign_or_scale_mismatches": 0}
    weight_min, weight_max = float("inf"), float("-inf")
    for first in range(0, len(ids), 3000):
        check_limits()
        end = min(first + 3000, len(ids))
        sl = slice(ptr[first], ptr[end])
        pre = np.arange(first, end, dtype=np.int32).repeat(out_degree[first:end])
        target = post[sl]
        w = weight[sl]
        count = np.rint(np.abs(w) / .275).astype(np.int32)
        unknown = uncertain[pre]
        key = group[pre] * width + group[target]
        stats = (None, count, count * (signs[pre] > 0), unknown, count * unknown)
        for row, values in enumerate(stats):
            group_stats[row] += np.bincount(key, values, minlength=n_bins).astype(np.int64)
        totals["contacts"] += int(count.sum())
        totals["self_edges"] += int((pre == target).sum())
        totals["single_contact_edges"] += int((count == 1).sum())
        totals["unknown_edges"] += int(unknown.sum())
        totals["unknown_contacts"] += int(count[unknown].sum())
        totals["sign_or_scale_mismatches"] += int(
            np.count_nonzero(w != count.astype(np.float32) * signs[pre] * .275))
        if w.size:
            weight_min, weight_max = min(weight_min, float(w.min())), max(weight_max, float(w.max()))

    # The normalized table need not be grouped by source. Check global totals in
    # place. Endpoint-level comparison against release rows is historical only.
    with memory_map(str(DATA / "normalized/edges.arrow"), "r") as mapped:
        norm = ipc.open_file(mapped)
        norm_rows, norm_contacts = 0, 0
        norm_schema = [(f.name, str(f.type)) for f in norm.schema]
        for b in range(norm.num_record_batches):
            check_limits()
            batch = norm.get_batch(b)
            norm_rows += len(batch)
            norm_contacts += int(batch["synapse_count"].to_numpy().sum(dtype=np.int64))
    by_pair = {}
    for i, source in enumerate(group_labels):
        for j, target in enumerate(group_labels):
            e, c, pos, ue, uc = map(int, group_stats[:, i * width + j])
            if e:
                by_pair[f"{source}->{target}"] = {
                    "edges": e, "contacts": c, "positive_contacts": pos,
                    "negative_contacts": c - pos, "unknown_sign_edges": ue,
                    "unknown_sign_contacts": uc, "unknown_contact_fraction": uc / c,
                }
    readouts = [{**entry, "graph_id": str(ids[entry["index"]]),
                 "type_normalized": str(types[entry["index"]]),
                 "side_annotation": str(ann.somaSide.iloc[entry["index"]]),
                 "superclass": str(classes[entry["index"]])} for entry in manifest["readouts"]]
    category = pd.Series(nodes.neurotransmitter.fillna(""))[uncertain].value_counts().to_dict()
    layers = ["R1-R6", "L1", "L2", "L3", "Mi1", "Tm3", "T4", "T5"]
    typed = {p: {key: int(count) for key, count in pd.Series(types).value_counts().items()
                 if key == p or (p in ("T4", "T5") and key.startswith(p))}
             for p in layers}
    output_record = {
        "runtime_hashes": fingerprints, "historical_source_check": historical,
        "graph_hash_matches_historical": fingerprints[str(RUNTIME / "graph.npz")]["sha256"] == historical["graph_sha256"],
        "source_loaded_hash_matches_lock": {
            str(root / name): fingerprints[str(root / name)]["sha256"] == expected[name]["sha256"]
            for name in ("annotations.feather", "neurotransmitters.feather")
            for root in (DATA, SNAPSHOT)
        },
        "raw_schema": {"annotations": ann_fields, "neurotransmitters": nt_fields,
                       "nt_non_null": nt_non_null, "nt_row_count": len(nt_table),
                       "normalized_edges": norm_schema},
        "matching": {"graph_id_normalized_order": id_match, "graph_superclass_matches": class_match,
                     "nt_consensus_rejoin_matches_all_normalized": bool(exact_nt),
                     "readout_id_type_side_match": all(
                         e["id"] == e["graph_id"] and e["type"] == e["type_normalized"]
                         and e["side"] == e["side_annotation"] for e in readouts)},
        "graph": {"n": len(ids), "edges": len(post), **totals,
                  "unknown_sign_neurons": int(uncertain.sum()), "unknown_category": category,
                  "weight_min_mv": weight_min, "weight_max_mv": weight_max,
                  "max_out_degree": int(out_degree.max()), "lamina": len(lamina), "sugar": len(sugar),
                  "initial_active": len(np.unique(np.r_[retina, lamina, sugar]))},
        "normalized": {"edges": norm_rows, "contacts": norm_contacts},
        "retina": {"mapped": len(retina), "total_R1_R6": int((types == "R1-R6").sum()),
                   "unique_uv": len(np.unique(uv, axis=0)), "unique_hexes": len(np.unique(hexes, axis=0)),
                   "annotation_root_sides": ann.rootSide.iloc[retina].value_counts(dropna=False).to_dict(),
                   "u_threshold_vs_root_side_discrepancies": int(
                       np.count_nonzero((uv[:, 0] < .5) != (ann.rootSide.iloc[retina].to_numpy() == "L"))),
                   "projection_confidence_median": float(np.median(confidence)),
                   "projection_confidence_below_0_8": int((confidence < .8).sum())},
        "typed_candidates": typed, "readouts": readouts, "directed_superclass_pairs": by_pair,
        "cpg_seed": {"index": 3625, "id": str(ids[3625]), "type": str(types[3625]),
                     "superclass": str(classes[3625])},
    }
    check_limits()
    with (output / "asset_audit.json").open("x", encoding="utf-8") as f:
        json.dump(output_record, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: output_record[k] for k in ("matching", "graph_hash_matches_historical",
                                                     "graph", "normalized", "retina", "typed_candidates")},
                     ensure_ascii=False, indent=2))
    return 0
