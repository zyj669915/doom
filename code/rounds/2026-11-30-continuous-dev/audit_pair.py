"""Independent ID, full inbound CSR, and historical L1 queue audit for pair 6."""
import csv
from collections import Counter

import numpy as np
import pyarrow.feather as feather

from shared import COLUMN, DATA, FROZEN, GRAPH, LATEST, OUT, read, sha, write_json


def sealed_checks():
    logs = {}
    for root in (COLUMN, FROZEN, LATEST):
        manifest = read(root / "manifest.json")
        bundle = manifest.get("artifacts_sha256", manifest.get("files"))
        digests = {}
        for rel, entry in bundle.items():
            expected = entry.get("sha256") if isinstance(entry, dict) else entry
            if not isinstance(expected, str) or len(expected) != 64:
                continue
            path = root / rel
            if not path.is_file() or sha(path) != expected.lower():
                raise ValueError(f"locked artifact mismatch: {path}")
            digests[rel] = expected
        logs[root.name] = {"manifest_sha256": sha(root / "manifest.json"), "file_hashes_verified": len(digests),
                            "schema_fields": list(manifest)}
    m = read(FROZEN / "manifest.json")
    graph_actual = sha(GRAPH)
    assert m["protected_files"][str(GRAPH)]["sha256"] == graph_actual
    assert sha(OUT / "column_mapping.json") == sha(FROZEN / "column_mapping.json")
    for name in ("resource_monitor.py", "legacy_resources.py"):
        assert sha(OUT / name) == sha(FROZEN / name)
    for name, root in (("A", COLUMN), ("D", FROZEN)):
        for p in (OUT / f"copies/arm_{name}/live").glob("*.py"):
            assert sha(p) == sha(root / p.relative_to(OUT))
    return logs, graph_actual


def sources(ptr, post, ids, wanted):
    look = np.flatnonzero(np.isin(post, np.asarray(wanted, dtype="i4")))
    return look, np.searchsorted(ptr, look, side="right") - 1


def run(out, check):
    logs, graph_sha = sealed_checks()
    check()
    with np.load(GRAPH, allow_pickle=False) as z:
        ptr, post, weight, ids = (z[k] for k in ("ptr", "post", "weight", "ids"))
    ann = feather.read_table(DATA / "annotations.feather",
                            columns=["bodyId", "type", "rootSide", "somaSide", "assignedOlHex1", "assignedOlHex2"],
                            memory_map=True).to_pandas().set_index("bodyId").loc[ids]
    norm = feather.read_table(DATA / "normalized/neurons.feather",
                              columns=["source_id", "neurotransmitter"], memory_map=True).to_pandas()
    assert np.array_equal(ids, norm.source_id)
    mapping = read(OUT / "column_mapping.json")
    chosen = [col for block in mapping["blocks"] for col in block["columns"] if col["hex"] == [27, 31]]
    assert [c["mi1_body_id"] for c in chosen] == [43577, 45008]
    rows = []
    for c in chosen:
        j = c["mi1"]
        assert int(ids[j]) == c["mi1_body_id"] and ann.iloc[j]["type"] == "Mi1"
        assert ids[c["l1"]] == c["l1_body_id"]
    targets = sorted({c[k] for c in chosen for k in ("mi1", "l1")})
    indices, pre = sources(ptr, post, ids, targets)
    for k, i in zip(indices, pre):
        j = int(post[k])
        a = ann.iloc[i]
        rows.append({"target_index": j, "target_body_id": int(ids[j]), "target_type": ann.iloc[j]["type"],
                     "source_index": int(i), "source_body_id": int(ids[i]), "source_type": a["type"],
                     "source_soma_side": a.somaSide, "source_root_side": a.rootSide,
                     "source_hex1": a.assignedOlHex1, "source_hex2": a.assignedOlHex2,
                     "transmitter_proxy": norm.neurotransmitter.iloc[i], "csr_edge_index": int(k),
                     "contacts": int(round(abs(float(weight[k])) / .275)), "weight_mv_eq": float(weight[k])})
    with (out / "pair6_inbound.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    records = []
    checked_roots = [root for root in (FROZEN, LATEST) if (root / "replay_raw/input_layout.npz").is_file()]
    for c in chosen:
        check()
        j = c["mi1"]
        inc = [r for r in rows if r["target_index"] == j]
        l1 = [r for r in inc if r["source_type"] == "L1"]
        c_result = {"eye": c["eye"], "mi1_index": j, "mi1_body_id": c["mi1_body_id"],
                    "hex": [int(ann.iloc[j].assignedOlHex1), int(ann.iloc[j].assignedOlHex2)],
                    "mi1_in_edges": len(inc), "soma_side": ann.iloc[j].somaSide,
                    "mi1_in_contacts": sum(r["contacts"] for r in inc),
                    "source_type_edges": dict(Counter(str(r["source_type"]) for r in inc)),
                    "l1_edges": l1, "archived_queues": []}
        assert l1
        for root in checked_roots:
            d = root / "replay_raw"
            with np.load(d / "input_layout.npz", allow_pickle=False) as z:
                ti = int(np.flatnonzero(z["target_graph_indices"] == j)[0])
                layout = z["l1_graph_indices"]
                weights = z["weights_mv"][:, ti]
            archive_sources = set(map(int, layout[weights != 0]))
            expected_sources = {r["source_index"] for r in l1}
            assert archive_sources == expected_sources
            for r in l1:
                assert weights[np.flatnonzero(layout == r["source_index"])[0]] == r["weight_mv_eq"]
            for stimulus in ("static_gray", "right_0", "right_8", "left_0", "left_8"):
                path = d / f"{stimulus}_capture.npz"
                if not path.exists():
                    continue
                with np.load(path, allow_pickle=False) as z:
                    counts = {str(src): int(z["l1"][:, np.flatnonzero(layout == src)[0]].sum())
                              for src in sorted(expected_sources)}
                    c_result["archived_queues"].append({"run": root.name, "stimulus": stimulus,
                        "window_ticks": len(z["l1"]), "source_events": counts})
        records.append(c_result)
    write_json(out / "pair6_audit.json", {"archived_manifests": logs, "graph_sha256": graph_sha,
                 "classification": "B", "targets": records})
    for x in records:
        print(x["eye"], x["mi1_body_id"], x["mi1_index"], x["mi1_in_edges"], x["l1_edges"], flush=True)
