"""T22: per-cell working point and propagation audit on the real connectome.

Reuses the real frozen graph and a short full-brain capture (3 conditions,
14 tics, retina model B). Inputs are reconstructed from actual edges:
  incoming(target, t) = sum_j W[j,target] * spikes_j(t)
so excitation/inhibition and event counts are edge-based, not frame counts.
Temporal resolution is 100 ms (one tic); we do NOT claim precise synaptic
timing below that. Classification thresholds are declared before running.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

if r"D:\fly\doomfly" not in sys.path:
    sys.path.insert(0, r"D:\fly\doomfly")

from shared import BRAIN_MANIFEST, FRAME_MS, GRAPH, read, write_json, arm

TICS = 14
WARM_MS = 300
ANGLES = [-30, 30]
CONDS = [("room", a) for a in ANGLES] + [("black", 0)]
CLASS_DV_MV = 1.0


def _capture(brain):
    return {k: getattr(brain, k).copy() for k in
            ("v", "g", "refractory", "queue", "queue_count", "counts",
             "luminance", "active", "active_flag", "nactive")} | {"cursor": brain.cursor}


def _restore(brain, snap):
    for k, v in snap.items():
        if k == "cursor":
            brain.cursor = v
        else:
            getattr(brain, k)[...] = v
    brain.total_spikes = 0
    brain.sim_ms = 0
    brain.stim.fill(0)
    brain.counts.fill(0)


def run(out, check):
    from t14_retina import _room_frames

    z = np.load(GRAPH)
    ids, superclass = z["ids"], z["superclass"]
    ptr, post, weight = z["ptr"], z["post"], z["weight"]
    n = len(ids)
    W = sp.csr_matrix((weight.astype(np.float32), post.astype(np.int32), ptr.astype(np.int32)),
                      shape=(n, n))
    Wpos = sp.csr_matrix((np.maximum(weight, 0).astype(np.float32), post.astype(np.int32),
                          ptr.astype(np.int32)), shape=(n, n)) if False else W.copy()
    Wpos.data = np.maximum(Wpos.data, 0)
    Wbin = W.copy()
    Wbin.data = np.ones_like(Wbin.data)
    check()

    vp = np.flatnonzero(np.isin(superclass, ("visual_projection", "visual_projection_tbc")))
    desc = np.flatnonzero(np.isin(superclass, ("descending_neuron", "descending_neuron_tbc")))
    stage_sets = {
        "retina_R1_R6": z["retina"],
        "lamina": z["lamina"],
        "ol_sensory": np.flatnonzero(superclass == "ol_sensory"),
        "ol_intrinsic_medulla_lobula": np.flatnonzero(superclass == "ol_intrinsic"),
        "visual_projection": vp,
        "descending": desc,
        "vnc_motor": np.flatnonzero(superclass == "vnc_motor"),
    }
    readout = read(BRAIN_MANIFEST)["readouts"]
    ridx = {int(e["index"]): f"{e['type']}_{e['side']}" for e in readout}

    brain = arm("D", "brain").StimBrain(GRAPH)
    snap = _capture(brain)
    ret = arm("D", "retina").Retina(brain.uv, mode="lattice")
    gain = 20.0 * ret.rgain
    rooms = _room_frames(out, ANGLES)
    black = np.zeros((480, 640, 3), np.uint8)

    counts_by_cond, V_by_cond = {}, {}
    net_by_cond, exc_by_cond, ev_by_cond = {}, {}, {}
    for family, angle in CONDS:
        _restore(brain, snap)
        ret.reset()
        for _ in range(WARM_MS // FRAME_MS):
            brain.step(ret.step(black, adapt=False), FRAME_MS, retina_gain_vec=gain)
        counts, Vs = [], []
        frame = rooms[angle] if family == "room" else black
        for _ in range(TICS):
            check()
            c, _ = brain.step(ret.step(frame, adapt=False), FRAME_MS, retina_gain_vec=gain)
            counts.append(c.astype(np.int16))
            Vs.append(brain.v.copy())
        key = f"{family}_{angle:+03d}"
        counts_by_cond[key] = np.stack(counts)
        V_by_cond[key] = np.stack(Vs)
        # per-tic edge-based inputs for every cell
        net, exc, ev = [], [], []
        for c in counts_by_cond[key]:
            cf = c.astype(np.float32)
            net.append(W.T.dot(cf))
            exc.append(Wpos.T.dot(cf))
            ev.append(Wbin.T.dot(cf))
        net_by_cond[key] = np.stack(net).astype(np.float32)
        exc_by_cond[key] = np.stack(exc).astype(np.float32)
        ev_by_cond[key] = np.stack(ev).astype(np.float32)

    keys = list(counts_by_cond)
    vp_slice = slice(0, len(vp))
    desc_slice = slice(len(vp), len(vp) + len(desc))

    def vmean(key, sl):
        return V_by_cond[key][:, sl].mean(axis=0)

    c30, cm30, cb = "room_+30", "room_-30", "black_+00"
    dV_vp = vmean(c30, vp) - vmean(cm30, vp)
    dV_de = vmean(c30, desc) - vmean(cm30, desc)

    # classification of visual-projection cells
    cls = {}
    for si, i in enumerate(vp):
        ev = float(ev_by_cond[c30][:, i].mean())
        net = float(net_by_cond[c30][:, i].mean())
        exc = float(exc_by_cond[c30][:, i].mean())
        spk = int(counts_by_cond[c30][:, i].sum())
        dv = abs(float(dV_vp[si]))
        if ev < 1.0:
            k = "A_no_input_events"
        elif net <= 0 and exc > 0:
            k = "C_inhibition_or_timing_cancel"
        elif spk == 0 and exc > 0 and dv < CLASS_DV_MV:
            k = "B_excitatory_but_subthreshold"
        elif spk == 0 and dv >= CLASS_DV_MV:
            k = "D_subthreshold_position_info_no_spikes"
        elif spk > 0 and dv >= CLASS_DV_MV:
            k = "E_spikes_with_position_info_unused"
        else:
            k = "F_unclassifiable_or_coverage"
        cls[k] = cls.get(k, 0) + 1

    def stage_row(name, idx):
        rows = [counts_by_cond[k][:, idx].sum(axis=1) for k in keys]
        spk = np.concatenate(rows)
        per_tic = np.stack([counts_by_cond[k][:, idx].sum(axis=1) for k in keys], 1)
        net = np.mean([net_by_cond[k][:, idx].mean() for k in keys])
        exc = np.mean([exc_by_cond[k][:, idx].mean() for k in keys])
        ev = np.mean([ev_by_cond[k][:, idx].mean() for k in keys])
        ncell = len(idx)
        allc = np.stack([counts_by_cond[k][:, idx] for k in keys])
        totals = allc.sum(axis=(0, 1))
        active = float(np.mean(totals > 0)) if ncell else 0.0
        return {"stage": name, "cells": ncell,
                "cells_with_spikes": int(np.sum(totals > 0)),
                "active_fraction": round(active, 4),
                "spikes_per_tic_mean": round(float(per_tic.mean()), 2),
                "spikes_per_cell_s": round(float(spk.sum() / (0.1 * ncell * len(keys) * TICS)), 4),
                "incoming_events_per_cell_tic": round(float(ev), 3),
                "net_input_per_cell_tic": round(float(net), 4),
                "excitatory_input_per_cell_tic": round(float(exc), 4)}

    rows = [stage_row(k, v) for k, v in stage_sets.items()]
    with (out / "propagation_budget.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # save features for T26
    np.savez_compressed(
        out / "t22_features.npz",
        vp_idx=vp, desc_idx=desc, ids_vp=ids[vp], ids_desc=ids[desc],
        **{f"counts_{k}": counts_by_cond[k][:, vp].astype(np.int16) for k in keys},
        **{f"counts_desc_{k}": counts_by_cond[k][:, desc].astype(np.int16) for k in keys},
        **{f"V_{k}": V_by_cond[k][:, vp] for k in keys},
        **{f"Vdesc_{k}": V_by_cond[k][:, desc] for k in keys},
        **{f"net_{k}": net_by_cond[k][:, vp] for k in keys},
        dV_vp=dV_vp, dV_desc=dV_de,
    )

    # per-cell detail for DNa02 / DNp20
    special = {}
    for i in (48, 146, 332, 131957, 489, 142493):
        special[ridx[i]] = {
            "class": next((k for k, _ in []), ""),
            "events": {k: round(float(ev_by_cond[k][:, i].mean()), 3) for k in keys},
            "net_input": {k: round(float(net_by_cond[k][:, i].mean()), 3) for k in keys},
            "V_mean_mV": {k: round(float(V_by_cond[k][:, i].mean()), 2) for k in keys},
            "spikes": {k: int(counts_by_cond[k][:, i].sum()) for k in keys},
        }

    summary = {
        "protocol": {"conditions": keys, "tics": TICS, "ms_per_tic": FRAME_MS,
                     "retina_model": "B (adapt off)", "temporal_resolution_ms": 100,
                     "thresholds": {"A_events_per_tic": "<1", "C_net": "<=0 with exc>0",
                                    "D_dV_mV": f">={CLASS_DV_MV}", "E": "spikes>0 and dV>=1"},
                     "note": "edge-based inputs; no claims below one tic"},
        "stages": rows,
        "vp_classes": cls,
        "vp_cells": int(len(vp)),
        "special_readouts": special,
        "angles_dV_mV": {"vp_mean": round(float(dV_vp.mean()), 3),
                         "vp_abs_mean": round(float(np.abs(dV_vp).mean()), 3),
                         "desc_mean": round(float(dV_de.mean()), 3)},
    }
    write_json(out / "working_point.json", summary)
    print(rows, cls, flush=True)


