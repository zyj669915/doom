"""Select anatomically auditable bilateral columns without reading activity."""
from collections import defaultdict
import itertools

import numpy as np
import pyarrow.feather as feather

from prepare_copies import CONFIG, DATA, GRAPH, load_arm, write_json

NEIGHBORS = {(1, 0), (0, 1), (1, 1), (-1, 0), (0, -1), (-1, -1)}


def close(a, b):
    return a == b or tuple(x - y for x, y in zip(a, b)) in NEIGHBORS


def build_map(check):
    with np.load(GRAPH, allow_pickle=False) as graph:
        ids, ptr, post, weights = (graph[k] for k in ("ids", "ptr", "post", "weight"))
        retina, uv, hexes = (graph[k] for k in ("retina", "uv", "hexes"))
    retina_model = load_arm("D", "retina").Retina(uv, mode="lattice", viewport="upstream")
    annot = feather.read_table(DATA / "annotations.feather",
        columns=["bodyId", "type", "rootSide", "somaSide", "assignedOlHex1", "assignedOlHex2"],
        memory_map=True).to_pandas().set_index("bodyId").loc[ids]
    labels = annot["type"].fillna("").to_numpy(dtype=str)
    side = annot.somaSide.fillna("").to_numpy(dtype=str)
    root_side = annot.rootSide.fillna("").to_numpy(dtype=str)
    coords = annot[["assignedOlHex1", "assignedOlHex2"]].to_numpy()
    l1 = np.flatnonzero(labels == "L1")
    mi1 = np.flatnonzero(labels == "Mi1")
    tm3 = np.flatnonzero(labels == "Tm3")
    t4 = np.char.startswith(labels, "T4") & ~np.char.endswith(labels, "unclear")
    by_coord = defaultdict(list)
    for i in np.r_[l1, mi1]:
        xy = coords[i]
        if side[i] in ("L", "R") and np.isfinite(xy).all() and np.array_equal(xy, np.rint(xy)):
            by_coord[labels[i], side[i], *map(int, xy)].append(int(i))

    def edges(i):
        s = slice(ptr[i], ptr[i + 1])
        return post[s], weights[s]

    inbound = defaultdict(list)
    for src in l1:
        j, w = edges(src)
        for dst, weight in zip(j, w):
            if labels[dst] in ("Mi1", "Tm3"):
                inbound[int(dst)].append((int(round(abs(float(weight)) / .275)), int(src)))
    for row in inbound.values():
        row.sort(reverse=True)
    tm3_for = defaultdict(list)
    for j in tm3:
        row = inbound[int(j)]
        if row and row[0][0] >= 5 and (len(row) == 1 or row[0][0] >= 1.25 * row[1][0]):
            val, parent = row[0]
            if side[j] == side[parent]:
                tm3_for[parent].append((val, int(j), row[1][0] if len(row) > 1 else 0))
    ret_for = defaultdict(list)
    for k, (i, coord, screen) in enumerate(zip(retina, hexes, uv)):
        eye = root_side[i]
        if eye not in ("L", "R") or (screen[0] < .5) != (eye == "L"):
            continue
        target, weight = edges(i)
        mask = (labels[target] == "L1") & (side[target] == eye)
        candidates = [(abs(float(w)), int(j)) for j, w in zip(target[mask], weight[mask])]
        if not candidates:
            continue
        candidates.sort(reverse=True)
        val, j = candidates[0]
        if np.array_equal(coords[j], coord) and (len(candidates) == 1 or val > candidates[1][0]):
            ret_for[j].append({"index": int(i), "body_id": int(ids[i]), "slot": k,
                               "rootSide": eye, "uv": [float(x) for x in screen],
                               "lattice_x_px": float(retina_model.node_uv[retina_model.cell_node[k], 0] * 639),
                               "contact_count": int(round(val / .275))})

    def t4_dest(i, eye):
        j, w = edges(i)
        return {int(k): int(round(abs(float(v)) / .275))
                for k, v in zip(j, w) if t4[k] and side[k] == eye}

    qualified = {}
    for key, srcs in by_coord.items():
        name, eye, x, y = key
        if name != "L1" or len(srcs) != 1:
            continue
        src = srcs[0]
        same_mi1 = by_coord.get(("Mi1", eye, x, y), [])
        if len(same_mi1) != 1 or not ret_for[src]:
            continue
        m = same_mi1[0]
        row = inbound[m]
        if not row or row[0][1] != src or row[0][0] < 5 or (len(row) > 1 and row[0][0] <= row[1][0]):
            continue
        m_dest = t4_dest(m, eye)
        candidates = []
        for strength, t, next_strength in tm3_for[src]:
            t_dest = t4_dest(t, eye)
            common = m_dest.keys() & t_dest.keys()
            if common:
                control = min(common, key=lambda z: (-(m_dest[z] + t_dest[z]), int(ids[z])))
                candidates.append((strength, t, next_strength, control, len(common),
                                   m_dest[control], t_dest[control]))
        candidates.sort(reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[0][0] == candidates[1][0]):
            continue
        strength, t, next_strength, j, n_common, m_t4, t_t4 = candidates[0]
        qualified[eye, x, y] = {"eye": eye, "hex": [x, y], "l1": src, "mi1": m, "tm3": t,
             "t4_shared_example": j, "t4_label": str(labels[j]), "t4_shared_count": n_common,
             "mi1_t4_count": m_t4, "tm3_t4_count": t_t4, "l1_mi1_contacts": row[0][0],
             "l1_tm3_contacts": strength, "l1_tm3_runner_up": next_strength,
             "l1_body_id": int(ids[src]), "mi1_body_id": int(ids[m]), "tm3_body_id": int(ids[t]),
             "t4_body_id": int(ids[j]), "retina": ret_for[src]}
    check()
    pairs = sorted({(x, y) for eye, x, y in qualified if ("L", x, y) in qualified
                    and ("R", x, y) in qualified})
    def column_x(eye, key):
        receptors = qualified[eye, *key]["retina"]
        return np.average([p["lattice_x_px"] for p in receptors],
                          weights=[p["contact_count"] for p in receptors])

    screen_x = {(eye, k): column_x(eye, k) for eye in ("L", "R") for k in pairs}
    neighbor_blocks = [(a, b) for a, b in itertools.combinations(pairs, 2) if close(a, b)
                       and all(4 <= abs(screen_x[eye, a] - screen_x[eye, b]) <= 28 for eye in ("L", "R"))]
    rng = np.random.default_rng(CONFIG["mapping_seed"])
    splits = [split for split, count in CONFIG["column_split_pair_counts"].items() for _ in range(count // 2)]
    blocks = []
    used = []
    used_cells = set()
    for pos in rng.permutation(len(neighbor_blocks)):
        a, b = neighbor_blocks[pos]
        if any(close(c, d) for c in used for d in (a, b)):
            continue
        children = [qualified[eye, *c] for c in (a, b) for eye in ("L", "R")]
        cells = {q[k] for q in children for k in ("l1", "mi1", "tm3")}
        if len(cells) != 12 or cells & used_cells:
            continue
        split = splits[len(blocks)]
        blocks.append({"block": len(blocks), "split": split, "columns": children})
        used += [a, b]
        used_cells |= cells
        if len(blocks) == len(splits):
            break
    return {"status": "PASS" if len(blocks) == len(splits) else "UNVERIFIED",
            "qualified_by_eye": {eye: sum(k[0] == eye for k in qualified) for eye in ("L", "R")},
            "bilateral_pairs": len(pairs), "eligible_neighbor_blocks": len(neighbor_blocks),
            "blocks": blocks, "excluded_retina_eye_disagreement": int(
              ((uv[:, 0] < .5) != (root_side[retina] == "L")).sum()),
            "l1_source_groups": {str(i): [str(side[i]), *map(int, coords[i])] if np.isfinite(coords[i]).all()
                                 else ["source", int(i)] for i in l1}}


def run(out, check):
    data = build_map(check)
    write_json(out / "column_mapping.json", data)
    print({k: v for k, v in data.items() if k not in ("blocks", "l1_source_groups")}, flush=True)
    for block in data["blocks"]:
        print(block["split"], block["block"], [f"{r['eye']} {r['hex']}" for r in block["columns"]], flush=True)
    return 0 if data["status"] == "PASS" else 3

