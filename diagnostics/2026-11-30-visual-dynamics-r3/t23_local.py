"""T23/T24/T25: local causal replay and dynamics candidates on real wiring.

Boundary is explicit: presynaptic spike events are replayed from the frozen
full-brain capture at 100 ms resolution; the local target's membrane, release
and feedback are integrated here at 1 ms. No weight or sign in the graph is
modified. Direct current injections are mechanism diagnostics only and never
enter a control path.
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
T_MS = TICS * FRAME_MS
DT = 1.0
THR = -35.0
RESET = -60.0

# Pre-declared calibration grid and failure conditions (not searched beyond this)
GAINS = (0.5, 1.0, 2.0, 4.0)
TAUS = (4.0, 8.0, 16.0)
VRESTS = (-60.0, -52.0, -45.0)


def _capture_brain(out, check):
    from t14_retina import _room_frames
    brain_mod = arm("D", "brain")
    brain = brain_mod.StimBrain(GRAPH)
    snap = {k: getattr(brain, k).copy() for k in
            ("v", "g", "refractory", "queue", "queue_count", "counts", "luminance",
             "active", "active_flag", "nactive")} | {"cursor": brain.cursor}
    ret = arm("D", "retina").Retina(brain.uv, mode="lattice")
    gain = 20.0 * ret.rgain
    black = np.zeros((480, 640, 3), np.uint8)
    rooms = _room_frames(out, [-30, 30])
    caps = {}
    for name, frame in (("minus30", rooms[-30]), ("plus30", rooms[30]), ("black", black)):
        for k, v in snap.items():
            if k == "cursor":
                brain.cursor = v
            else:
                getattr(brain, k)[...] = v
        brain.total_spikes = 0
        brain.sim_ms = 0
        brain.stim.fill(0)
        ret.reset()
        for _ in range(3):
            brain.step(ret.step(black, adapt=False), FRAME_MS, retina_gain_vec=gain)
        rows = []
        for _ in range(TICS):
            check()
            c, _ = brain.step(ret.step(frame, adapt=False), FRAME_MS, retina_gain_vec=gain)
            rows.append(c.astype(np.int16))
        caps[name] = np.stack(rows)
    return caps, brain


def _column(W, target):
    csc = W.tocsc()
    col = csc[:, target]
    return col.indices.astype(np.int64), col.data.astype(np.float32)


def _simulate(events, weights, *, gain=1.0, tau_m=8.0, tau_syn=5.0, vrest=-52.0,
              mode="lif", graded_slope=6.0, graded_half=-50.0, thr=THR, i_ext=0.0):
    """Target-level model. events[t, j] are presynaptic spike counts per 100 ms bin."""
    pre = len(weights)
    v = vrest
    g = 0.0
    out = np.zeros(int(T_MS / DT), np.float32)
    spikes = 0
    releases = np.zeros_like(out)
    for k in range(len(out)):
        t_bin = min(int((k * DT) // 100), events.shape[0] - 1)
        e = events[t_bin]
        if mode == "hybrid":
            # presynaptic graded release: real event counts -> continuous rate
            g += DT * float(np.dot(e / 100.0, weights)) * gain
        elif k % 100 == 0:
            g = g + float(np.dot(e, weights)) * gain
        g *= np.exp(-DT / tau_syn)
        drive = g + i_ext
        if mode == "graded":
            v += DT * (-(v - vrest) / tau_m + drive)
            r = 1.0 / (1.0 + np.exp(-(v - graded_half) / graded_slope))
            releases[k] = r
            out[k] = v
        else:
            v += DT * (-(v - vrest) / tau_m + drive)
            if v >= thr:
                v = RESET
                spikes += 1
                out[k] = 1.0
            else:
                out[k] = v
        if mode == "graded" and v > -20:
            v = -20
    return {"v": out, "spikes": spikes, "release": releases}


def run(out, check):
    caps, brain = _capture_brain(out, check)
    z = np.load(GRAPH)
    ids = z["ids"]
    ptr, post, weight = z["ptr"], z["post"], z["weight"]
    n = len(ids)
    W = sp.csr_matrix((weight.astype(np.float32), post.astype(np.int32), ptr.astype(np.int32)),
                      shape=(n, n))
    vp = np.flatnonzero(np.isin(z["superclass"], ("visual_projection", "visual_projection_tbc")))

    counts_plus = caps["plus30"].sum(0).astype(np.float32) / TICS
    # incoming excitatory strength of each vp cell from actually active sources
    active_cells = np.flatnonzero(caps["plus30"].sum(0) > 0)
    Wact = W[active_cells].copy()
    Wact.data = np.maximum(Wact.data, 0)
    incoming_exc = np.asarray(Wact.sum(0)).ravel()
    # choose a target with real excitatory input and at least one spike overall
    cand = vp[np.argsort(-incoming_exc[vp])[:200]]
    target = int(cand[np.argmax(caps["plus30"].sum(0)[cand])])
    pre_idx, pre_w = _column(W, target)
    strength = np.abs(pre_w) * caps["plus30"].sum(0)[pre_idx]
    keep = np.argsort(-strength)[:60]
    pre_idx, pre_w = pre_idx[keep], pre_w[keep]
    events = {k: caps[k][:, pre_idx].astype(np.float32) for k in caps}
    check()

    def replay(name, **kw):
        return _simulate(events[name], pre_w, **kw)

    # ---- T23 causal replay table ----
    rows = []
    def add(name, cond, r, note=""):
        v = r["v"]
        rows.append({"test": name, "condition": cond,
                     "mean_v": round(float(v.mean()), 3), "peak_v": round(float(v.max()), 3),
                     "spikes": int(r["spikes"]), "saturation": bool(np.mean(v >= -20.01) > 0.2),
                     "note": note})

    for cur in (20, 50, 100, 300):
        # direct current is a constant added through the same synaptic gain path
        r = _simulate(events["plus30"] * 0.0, pre_w, i_ext=float(cur))
        add(f"direct_current_{cur}", "mechanism", r, "diagnostic only")
    for cond in ("plus30", "minus30", "black"):
        add(f"replay_{cond}", cond, replay(cond))
    rng = np.random.default_rng(11)
    shuffled = {k: v[rng.permutation(len(v))] for k, v in events.items()}
    add("replay_plus30_bin_shuffled", "plus30", _simulate(shuffled["plus30"], pre_w),
        "event count preserved, timing shuffled")
    for cond in ("plus30", "minus30"):
        pos = np.maximum(pre_w, 0); neg = np.minimum(pre_w, 0)
        add(f"replay_{cond}_exc_only", cond, _simulate(events[cond], pos))
        add(f"replay_{cond}_inh_only", cond, _simulate(events[cond], neg))
    # baseline working point sweep
    for vr in (-60.0, -52.0, -45.0):
        add("replay_plus30_vrest", "plus30", replay("plus30", vrest=vr))

    keys = list(rows[0])
    with (out / "causal_replay.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    # ---- T24 calibration grid (pre-declared) ----
    cal = []
    for gain in GAINS:
        for tau in TAUS:
            for vr in VRESTS:
                rp = replay("plus30", gain=gain, tau_m=tau, vrest=vr)
                rm = replay("minus30", gain=gain, tau_m=tau, vrest=vr)
                sel = float(rp["v"].mean() - rm["v"].mean())
                cal.append({"gain": gain, "tau_m_ms": tau, "vrest_mV": vr,
                            "spikes_plus30": int(rp["spikes"]), "spikes_minus30": int(rm["spikes"]),
                            "mean_v_plus30": round(float(rp["v"].mean()), 3),
                            "mean_v_minus30": round(float(rm["v"].mean()), 3),
                            "selectivity_mV": round(sel, 4),
                            "saturated": bool(np.mean(rp["v"] >= -20.01) > 0.2)})
    with (out / "calibration.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cal[0])); w.writeheader(); w.writerows(cal)
    best = max(cal, key=lambda r: (r["spikes_plus30"] + r["spikes_minus30"],
                                   abs(r["selectivity_mV"]), -abs(r["gain"] - 1.0)))
    check()

    # ---- T25 model comparison ----
    hyb = []
    params = {"gain": best["gain"], "tau_m": best["tau_m_ms"], "vrest": best["vrest_mV"]}
    for name, kw in (("A_frozen_LIF", {}),
                     ("B_calibrated_LIF", params),
                     ("C_graded_target", {**params, "mode": "graded"}),
                     ("D_hybrid_graded_input", {**params, "mode": "hybrid", "tau_syn": 10.0})):
        rp = replay("plus30", **kw); rm = replay("minus30", **kw)
        v = rp["v"]
        sat = float(np.mean(v >= -20.01))
        hyb.append({"model": name, "params": params if name != "A_frozen_LIF" else {},
                    "spikes_plus30": int(rp["spikes"]), "spikes_minus30": int(rm["spikes"]),
                    "mean_v_plus30": round(float(v.mean()), 3),
                    "dynamic_range_mV": round(float(np.percentile(v, 95) - np.percentile(v, 5)), 3),
                    "saturation_fraction": round(sat, 4),
                    "selectivity_mV": round(float(v.mean() - rm["v"].mean()), 4),
                    "stable": bool(sat < 0.2 and np.isfinite(v).all()),
                    "release_mean": round(float(rp["release"].mean()), 4) if name == "C_graded_target" else None})
    with (out / "hybrid_results.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hyb[0])); w.writeheader(); w.writerows(hyb)

    summary = {"target_index": target, "target_id": str(ids[target]),
               "target_incoming_edges": int(len(_column(W, target)[0])),
               "presyn_cells": int(len(pre_idx)), "presyn_ids": [str(ids[i]) for i in pre_idx[:10]],
               "presyn_weight_sum": round(float(pre_w.sum()), 3),
               "event_total_plus30": int(events["plus30"].sum()),
               "boundary": "presynaptic spikes replayed from frozen full-brain capture at 100 ms; "
                           "target membrane/release integrated at 1 ms; no third-order local feedback",
               "declared_grid": {"gains": GAINS, "taus_ms": TAUS, "vrest_mV": VRESTS},
               "failure_conditions": "saturation>0.2, non-finite, or no selectivity improvement",
               "best_calibration": best}
    write_json(out / "local_summary.json", summary)
    print("target", target, ids[target], "presyn", len(pre_idx), "best", best, flush=True)
    print(hyb, flush=True)


