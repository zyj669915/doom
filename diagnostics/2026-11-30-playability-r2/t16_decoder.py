"""T16: engineering readout side-branch, offline only.

The connectome is frozen; no weight is changed. Samples are the 14 per-tic
feature vectors of each development bearing, so the decoder sees 70 rows;
cross-validation still holds out an entire bearing, never a tic.
Old layouts (41047/41057) are historical and are not reused. No independent
test layout exists yet: every number is exploratory.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from shared import arm, write_json

FEATURES = ["dnp20_L", "dnp20_R", "dnp20_diff", "dna02_L", "dna02_R",
            "dnpe017_L", "dnpe017_R", "vp_rate", "desc_rate"]
ANGLES = [-30, -15, 0, 15, 30]


def _rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _ridge(X, y, alpha=10.0):
    X1 = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    A = X1.T @ X1 + alpha * np.eye(X1.shape[1])
    A[-1, -1] -= alpha
    return np.linalg.solve(A, X1.T @ y)


def _loao_tic(X, y, groups):
    preds = {}
    for g in np.unique(groups):
        tr = groups != g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        w = _ridge((X[tr] - mu) / sd, y[tr])
        p = ((X[groups == g] - mu) / sd) @ w[:-1] + w[-1]
        preds[int(g)] = float(np.mean(p))
    return preds


def run(out, check):
    resp = _rows(Path(r"D:\doom\diagnostics\2026-11-30-playability-r2\runs\t15_openloop\angle_response.csv"))
    X, y, g = [], [], []
    for a in ANGLES:
        for r in resp:
            if r["model"] == "A" and r["condition"] == f"room_{a:+03d}":
                X.append([float(r[f]) for f in FEATURES]); y.append(a); g.append(a)
    X, y, g = np.asarray(X), np.asarray(y, float), np.asarray(g)
    preds = _loao_tic(X, y, g)
    summary = {"feature_set": FEATURES, "samples": len(y), "features": len(FEATURES),
               "alpha": 10.0, "cv": "leave-one-bearing-out (all tics of that bearing held out)",
               "note": "development bearings only; no independent test layout",
               "brain_decoder": {"predictions": {k: round(v, 2) for k, v in preds.items()},
                                 "sign_accuracy": float(np.mean([np.sign(preds[a]) == np.sign(a) for a in ANGLES])),
                                 "mae_deg": float(np.mean([abs(preds[a] - a) for a in ANGLES]))}}
    rng = np.random.default_rng(7)
    acc = []
    for _ in range(200):
        perm = rng.permutation(y)
        p = _loao_tic(X, perm, g)
        acc.append(np.mean([np.sign(p[a]) == np.sign(perm[g == a].mean()) for a in ANGLES]))
    summary["shuffled_label_sign_accuracy_mean"] = float(np.mean(acc))
    summary["fixed_action_sign_accuracy"] = 0.2
    # Per-feature correlation with bearing (5 development points); this is the
    # interpretable check behind the ridge result.
    means = {f: [float(np.mean([float(r[f]) for r in resp
                               if r["model"] == "A" and r["condition"] == f"room_{a:+03d}"])) for a in ANGLES]
             for f in FEATURES}
    corr = {f: (0.0 if np.std(v) < 1e-12 else float(np.corrcoef(v, ANGLES)[0, 1])) for f, v in means.items()}
    best = max(corr, key=lambda k: abs(corr[k]))
    summary["feature_correlation"] = {k: round(v, 3) for k, v in corr.items()}
    summary["best_feature"] = {"name": best, "r": round(corr[best], 3),
                               "monotone_increasing": bool(np.all(np.diff(means[best]) > 0))}

    # Matched-capacity retina readout: 7 zone means, one feature fit, 5 points.
    from t14_retina import _room_frames
    ret = arm("D", "retina").Retina(np.load(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")["uv"],
                                    mode="lattice")
    frames = _room_frames(out, ANGLES)
    Xr, degrees = [], []
    for a in ANGLES:
        check()
        r = ret.step(frames[a], adapt=False)
        nodes = np.zeros(len(ret.node_uv), np.float32)
        nodes[ret.cell_node] = r
        xs = ret.node_uv[:, 0]
        feats = []
        for lo, hi in ((0.0, 0.6), (0.4, 1.0)):
            for z in range(3):
                m = (xs >= lo + (hi - lo) * z / 3) & (xs < lo + (hi - lo) * (z + 1) / 3)
                feats.append(float(nodes[m].mean()) if m.any() else 0.0)
        Xr.append(feats); degrees.append(a)
    Xr, degrees = np.asarray(Xr), np.asarray(degrees, float)
    # horizontal centroid of the response (single physically meaningful feature)
    cent = []
    for i, a in enumerate(ANGLES):
        wgt = np.maximum(Xr[i][:6], 0.0)
        pos = np.array([0.1, 0.3, 0.5, 0.6, 0.8, 0.9])
        cent.append(float((wgt * pos).sum() / max(wgt.sum(), 1e-9)))
    cent = np.asarray(cent)
    rcoef = float(np.corrcoef(cent, degrees)[0, 1])
    rpred = np.polyval(np.polyfit(cent, degrees, 1), cent)
    summary["retina_matched"] = {"centroid": [round(v, 3) for v in cent],
                                 "pearson_r": round(rcoef, 3),
                                 "sign_accuracy": float(np.mean([np.sign(p) == np.sign(a) for p, a in zip(rpred, degrees)]))}

    base = {m: float(np.mean([float(r["dnp20_diff"]) for r in resp if r["model"] == m and r["condition"] == "black"]))
            for m in ("A", "B")}
    rule = {}
    for m in ("A", "B"):
        vals = []
        for a in ANGLES:
            v = float(np.mean([float(r["dnp20_diff"]) for r in resp if r["model"] == m and r["condition"] == f"room_{a:+03d}"]))
            vals.append(v - base[m])
        rule[m] = {"black_bias": round(base[m], 3), "corrected": [round(v, 3) for v in vals],
                   "sign_accuracy": float(np.mean([np.sign(v) == np.sign(a) for v, a in zip(vals, ANGLES)])),
                   "all_positive_before_correction": bool(all(v > 0 for v in vals))}
    summary["dnp20_bias_corrected_rule"] = rule

    write_json(out / "decoder_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)

