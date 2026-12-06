"""Is the wiring correct? Seven checks that do not depend on the decoder.

1. counts      graph.npz vs manifest.json
2. threshold   re-derive the >=5-contact mask, compare with W.nnz
3. signs       inhibitory neurons keep a negative weight into their targets
4. reach       from photoreceptors, BFS the graph; do descending neurons receive it?
5. retina      light on the left eye only -> does only the left eye input light up?
6. depth       |state| by superclass, to see how much signal survives to the DN layer
7. blind       zero drive -> zero state everywhere

    python audit_wiring.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from viz import Brain
from arena import Layout, sweep, Arena

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "wiring_audit.json"


def bfs_hops(W, seeds, targets, max_hops=12):
    """Fraction of `targets` reached after k hops, and hops to first contact."""
    n = W.shape[0]
    fwd = ((W != 0).astype(np.int8)).T.tocsr()  # pre -> post
    seen = np.zeros(n, bool)
    seen[seeds] = True
    frontier = np.flatnonzero(seen)
    curve = []
    first = None
    for k in range(1, max_hops + 1):
        nxt = np.unique(fwd[frontier].indices) if len(frontier) else np.array([], int)
        new = nxt[~seen[nxt]]
        seen[new] = True
        frontier = new
        curve.append(dict(hop=k, reached=int(seen.sum()), frac=float(seen.sum() / n),
                          target_hit=float(seen[targets].mean()) if len(targets) else 0.0))
        if first is None and targets is not None and seen[targets].any():
            first = k
        if not len(new):
            break
    return curve, first, seen


def main():
    brain = Brain()
    net = brain.net
    import sys
    sys.path.insert(0, str(HERE.parent / "2026-12-06-connectome-rnn-r13"))
    from controller import read_graph, DEFAULT_ROOT
    a, m = read_graph(DEFAULT_ROOT)
    man = json.loads((Path(DEFAULT_ROOT) / "manifest.json").read_text(encoding="utf-8"))
    z = np.load(Path(r"D:\fly\doomfly\outputs\doom\malecns_v1") / "graph.npz", allow_pickle=False)

    res = {}
    # 1 counts
    res["counts"] = dict(
        neurons=int(net.n), compiled_neurons=int(len(a["neuron_body_id"])),
        edges_source=int(len(a["csr_indices"])),
        declared_edges=int(man.get("edges", -1)),
        graph_npz_edges=int(len(z["post"])),
        retina_compiled=int(len(np.asarray(a["retina"]))) if "retina" in a else -1,
        retina_declared=int(man.get("retina_mapped", -1)),
    )
    res["counts"]["match"] = bool(
        res["counts"]["neurons"] == res["counts"]["compiled_neurons"]
        and res["counts"]["edges_source"] == res["counts"]["graph_npz_edges"])

    # 2 two artifacts of the same scan must agree edge by edge
    # (row order is fixed by ptr; order *within* a row may legitimately differ)
    ptr_c = np.asarray(a["csr_indptr"])
    post_c = np.asarray(a["csr_indices"])
    same_ptr = bool(np.array_equal(ptr_c, z["ptr"]))
    res["artifacts"] = dict(ptr_identical=same_ptr,
                            compiled_edges=int(len(post_c)), npz_edges=int(len(z["post"])))
    rng = np.random.default_rng(0)
    rows = rng.choice(net.n - 1, size=400, replace=False)
    same_set = 0
    for r in rows:
        s, e = ptr_c[r], ptr_c[r + 1]
        if np.array_equal(np.sort(post_c[s:e]), np.sort(z["post"][s:e])):
            same_set += 1
    res["artifacts"]["row_sets_identical_frac"] = same_set / len(rows)

    # 3 contact threshold re-derived from the compiled file
    counts = np.asarray(a["csr_count"])
    keep = counts >= int(net.stats["min_contacts"])
    res["threshold"] = dict(min_contacts=int(net.stats["min_contacts"]),
                            contacts_ge_min=int(keep.sum()),
                            net_threshold_edges=int(net.stats["threshold_edges"]),
                            net_nonzero_edges=int(net.stats["nonzero_edges"]),
                            match=int(keep.sum()) == int(net.stats["threshold_edges"]))

    # 4 signs: inhibitory *source* -> negative weight in W
    # W is CSR (target, source): rows are targets, columns are sources
    sign = np.asarray(a["neuron_sign"])
    W = net.W.tocsr()
    pre = W.indices
    agree = (np.sign(W.data) == np.sign(sign[pre]))
    res["signs"] = dict(inhibitory_neurons=int((sign < 0).sum()),
                        excitatory_neurons=int((sign > 0).sum()),
                        silent_neurons=int((sign == 0).sum()),
                        weight_sign_agreement=float(agree.mean()),
                        weight_nnz=int(W.nnz))

    # 5 per row, the kept contacts and the npz weights must be the same multiset
    w_npz = z["weight"]
    good = 0
    for r in rows[:200]:
        s, e = ptr_c[r], ptr_c[r + 1]
        ca = counts[s:e]
        m = ca >= int(net.stats["min_contacts"])
        if not m.any():
            good += 1
            continue
        lhs = np.sort(np.log1p(ca[m].astype(np.float64)))
        rhs = np.sort(np.abs(w_npz[s:e][m].astype(np.float64)))
        if lhs.shape == rhs.shape and np.allclose(lhs, rhs, rtol=1e-4, atol=1e-4):
            good += 1
    res["weight_identity"] = dict(
        note="weight == log1p(contacts) * sign(source), tested row by row",
        rows_tested=200, rows_matching=good, frac_matching=good / 200)

    # 4 reachability from the eye
    curve, first_dn, seen = bfs_hops(W, net.inputs, net.dn, max_hops=12)
    res["reach"] = dict(curve=curve, hops_to_first_dn=first_dn,
                        frac_dn_reached=float(seen[net.dn].mean()),
                        frac_vnc_motor_reached=float(seen[net.motors].mean()),
                        frac_all=float(seen.mean()))

    # 5 retina lateralisation: drive left-eye columns only
    eye = net.directions
    left = eye[:, 1] > 0
    rgb = np.zeros((1, len(eye), 3), np.float32)
    rgb[0, left] = [1.0, 1.0, 1.0]
    state = np.zeros((net.n, 1), np.float32)
    act = net.step_rgb(rgb, state, steps=12)
    cols = net.input_col
    lv = act[net.inputs, 0]
    is_left = left[cols]  # per input cell, via its eye column
    res["retina"] = dict(left_cols=int(left.sum()), right_cols=int((~left).sum()),
                         left_cells=int(is_left.sum()), right_cells=int((~is_left).sum()),
                         left_mean=float(np.mean(np.abs(lv[is_left]))),
                         right_mean=float(np.mean(np.abs(lv[~is_left]))),
                         ratio=float(np.mean(np.abs(lv[is_left])) /
                                     (np.mean(np.abs(lv[~is_left])) + 1e-12)))

    # 6 depth profile of a full bright field
    rgb2 = np.ones((1, len(eye), 3), np.float32)
    act2 = net.step_rgb(rgb2, np.zeros((net.n, 1), np.float32), steps=15)
    sup = z["superclass"]
    prof = {}
    for name in ("optic_lobe_intrinsic", "optic", "central_brain", "descending_neuron", "vnc_motor"):
        m = sup == name
        if m.any():
            prof[name] = float(np.median(np.abs(act2[m, 0])))
    prof["_all"] = float(np.median(np.abs(act2[:, 0])))
    named_idx = np.array([i for v in brain.slot_idx.values() for i in v])
    prof["_named_cells"] = float(np.median(np.abs(act2[named_idx, 0])))
    res["depth"] = prof

    # 7 no drive at all (visibility mask off, not black paint)
    zero = net.step_rgb(np.zeros((1, len(eye), 3), np.float32),
                        np.zeros((net.n, 1), np.float32), steps=12,
                        visible=np.zeros((1, len(eye)), bool))
    res["blind"] = dict(max_abs=float(np.max(np.abs(zero))))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()