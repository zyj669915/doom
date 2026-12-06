"""Reconcile every current CSR endpoint/weight against the normalized snapshot."""
import json

from numba import njit
import numpy as np

from asset_audit import DATA, RUNTIME, SNAPSHOT, digest, feather, ipc, memory_map, transmitter_signs


@njit(cache=True)
def verify_batch(pre, target, contacts, ptr, post, weights, offsets, signs):
    bad = np.zeros(3, dtype=np.int64)
    for i in range(len(pre)):
        src = pre[i]
        edge = offsets[src]
        if edge >= ptr[src + 1]:
            bad[0] += 1
            continue
        offsets[src] = edge + 1
        if post[edge] != target[i]:
            bad[1] += 1
        # prepare.py multiplies in float32 twice.
        expected = np.float32(np.float32(contacts[i]) * signs[src] * np.float32(.275))
        if weights[edge] != expected:
            bad[2] += 1
    return bad


def run(output, check_limits):
    with np.load(RUNTIME / "graph.npz", allow_pickle=False) as graph:
        ptr, post, weights = (graph[k] for k in ("ptr", "post", "weight"))
        retina, lamina = (graph[k] for k in ("retina", "lamina"))
    nodes = feather.read_table(DATA / "normalized/neurons.feather",
                               columns=["cell_type", "neurotransmitter", "superclass"],
                               memory_map=True).to_pandas()
    signs, uncertain = transmitter_signs(nodes.neurotransmitter)
    types = nodes.cell_type.fillna("").astype(str).to_numpy(dtype=str)
    sc = nodes.superclass.fillna("").astype(str).to_numpy(dtype=str)
    snapshot_pairs = {}
    for name in ("edges.arrow", "neurons.feather", "neuron_ids.npy", "report.json"):
        a, b = (digest(root / "normalized" / name, check_limits) for root in (DATA, SNAPSHOT))
        snapshot_pairs[name] = {"runtime": a, "snapshot": b, "match": a["sha256"] == b["sha256"]}
    groups = {
        "R1_R6_mapped": np.isin(np.arange(len(types)), retina),
        "R1_R6_unmapped": (types == "R1-R6") & ~np.isin(np.arange(len(types)), retina),
        "L1": types == "L1", "L2": types == "L2", "L3": types == "L3",
        "lamina_driven": np.isin(np.arange(len(types)), lamina),
        "Mi1": types == "Mi1", "Tm3": types == "Tm3",
        "T4": np.char.startswith(types, "T4"), "T5": np.char.startswith(types, "T5"),
        "visual_projection": sc == "visual_projection", "descending": sc == "descending_neuron",
        "vnc_intrinsic": sc == "vnc_intrinsic", "vnc_motor": sc == "vnc_motor",
    }
    pairs = [("R1_R6_mapped", x) for x in ("L1", "L2", "L3")]
    pairs += [(x, y) for x in ("L1", "L2", "L3") for y in ("Mi1", "Tm3", "T4", "T5")]
    pairs += [(x, y) for x in ("Mi1", "Tm3") for y in ("T4", "T5")]
    pairs += [(x, y) for x in ("T4", "T5") for y in ("visual_projection", "descending")]
    pairs += [("visual_projection", "descending"),
              ("descending", "vnc_intrinsic"), ("descending", "vnc_motor")]
    records = {f"{x}->{y}": np.zeros(6, np.int64) for x, y in pairs}
    offsets = ptr[:-1].copy()
    mismatches = np.zeros(3, dtype=np.int64)
    with memory_map(str(DATA / "normalized/edges.arrow"), "r") as mapped:
        reader = ipc.open_file(mapped)
        for i in range(reader.num_record_batches):
            check_limits()
            batch = reader.get_batch(i)
            pre, target, count = (batch[k].to_numpy() for k in ("pre_index", "post_index", "synapse_count"))
            mismatches += verify_batch(pre, target, count, ptr, post, weights, offsets, signs)
            for src, dst in pairs:
                mask = groups[src][pre] & groups[dst][target]
                sources, contacts = pre[mask], count[mask].astype(np.int64)
                unknown = uncertain[sources]
                records[f"{src}->{dst}"] += [len(sources), contacts.sum(),
                    contacts[signs[sources] > 0].sum(), contacts[signs[sources] < 0].sum(),
                    unknown.sum(), contacts[unknown].sum()]
    fields = ("edges", "contacts", "positive_contacts", "negative_contacts",
              "unknown_sign_edges", "unknown_sign_contacts")
    payload = {
        "status": "PASS" if not mismatches.any() and np.array_equal(offsets, ptr[1:]) else "FAIL",
        "csr_vs_normalized": {"declared_rows": len(post), "extra_normalized_rows": int(mismatches[0]),
                              "endpoint_mismatches": int(mismatches[1]), "weight_mismatches": int(mismatches[2]),
                              "unmatched_csr_edges": int((ptr[1:] - offsets).sum())},
        "snapshot_hashes": snapshot_pairs,
        "layer_pairs": {key: dict(zip(fields, map(int, row))) for key, row in records.items()},
    }
    with (output / "csr_check.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps(payload["csr_vs_normalized"], indent=2))
    return 0 if payload["status"] == "PASS" else 3
