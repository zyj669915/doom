"""T15: open-loop system identification of the frozen brain.

For every stimulus condition the brain is reset to the *same* initial state,
warmed up 300 ms in black, then driven for 14 tics at 100 ms/tick (the run-time
FRAME_MS). The network never controls the game here: frames are pre-rendered.

Conditions: original panel room at -30/-15/0/+15/+30 deg; basic scenario;
black; near-black RGB(7,7,7); grey. Both retina models A (adapt on) and B
(adapt off) are driven through the identical protocol.
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

if r"D:\fly\doomfly" not in sys.path:
    sys.path.insert(0, r"D:\fly\doomfly")

from shared import BRAIN_MANIFEST, DT, FRAME_MS, GRAPH, read, write_json, arm

TICS = 14
WARM_MS = 300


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
    from t14_retina import _basic_frame, _room_frames

    brain_mod = arm("D", "brain")
    retina_mod = arm("D", "retina")
    readout_mod = arm("D", "readout")

    brain = brain_mod.StimBrain(GRAPH)
    snap = _capture(brain)
    ids = np.load(GRAPH)["ids"]
    superclass = np.load(GRAPH)["superclass"]
    groups = readout_mod.superclass_indices(superclass, ("visual_projection", "descending_neuron",
                                                          "vnc_motor", "ol_sensory", "cb_intrinsic"))
    n_group = {k: max(len(v), 1) for k, v in groups.items()}

    entries = read(BRAIN_MANIFEST)["readouts"]
    idx = {(e["type"], e["side"]): int(e["index"]) for e in entries}
    dnp20 = (idx[("DNp20", "L")], idx[("DNp20", "R")])
    dna02 = (idx[("DNa02", "L")], idx[("DNa02", "R")])
    dnpe = (idx[("DNpe017", "L")], idx[("DNpe017", "R")])
    dec = readout_mod.MeasuredReadout(read(BRAIN_MANIFEST), None, brain.n)

    angles = [-30, -15, 0, 15, 30]
    rooms = _room_frames(out, angles)
    basic = _basic_frame()
    conds = [("room", a, rooms[a]) for a in angles]
    conds.append(("basic", 0, basic))
    conds.append(("black", 0, np.zeros((480, 640, 3), np.uint8)))
    conds.append(("nearblack", 0, np.full((480, 640, 3), 7, np.uint8)))
    conds.append(("grey", 0, np.full((480, 640, 3), 128, np.uint8)))

    rows = []
    totals = {}
    check()
    for model in ("A", "B"):
        ret = retina_mod.Retina(brain.uv, mode="lattice")
        gain = 20.0 * ret.rgain
        black = np.zeros((480, 640, 3), np.uint8)
        for family, angle, frame in conds:
            _restore(brain, snap)
            ret.reset()
            dec.rates[:] = 0.0
            for _ in range(WARM_MS // FRAME_MS):
                brain.step(ret.step(black, adapt=(model == "A")), FRAME_MS, retina_gain_vec=gain)
            total = np.zeros(brain.n, np.int32)
            for tic in range(1, TICS + 1):
                check()
                resp = ret.step(frame, adapt=(model == "A"))
                counts, _ = brain.step(resp, FRAME_MS, retina_gain_vec=gain)
                total += counts
                c = counts.astype(np.float64)
                d = c[dnp20[1]] - c[dnp20[0]]
                g = {k: float(c[v].sum()) / (0.1 * n_group[k]) for k, v in groups.items()}
                rows.append({
                    "model": model, "condition": f"{family}_{angle:+03d}" if family == "room" else family,
                    "angle": angle if family == "room" else "",
                    "tic": tic, "spikes_total": int(counts.sum()),
                    "dnp20_L": int(c[dnp20[0]]), "dnp20_R": int(c[dnp20[1]]),
                    "dnp20_diff": float(d), "dnp20_turn": float(np.clip(0.10 * d, -6, 6)),
                    "dna02_L": int(c[dna02[0]]), "dna02_R": int(c[dna02[1]]),
                    "dna02_V_L": round(float(brain.v[dna02[0]]), 2),
                    "dna02_V_R": round(float(brain.v[dna02[1]]), 2),
                    "dnpe017_L": int(c[dnpe[0]]), "dnpe017_R": int(c[dnpe[1]]),
                    "vp_rate": round(g["visual_projection"], 3),
                    "desc_rate": round(g["descending_neuron"], 3),
                    "vnc_rate": round(g["vnc_motor"], 3),
                    "sensory_rate": round(g["ol_sensory"], 3),
                })
            totals[f"{model}|{family}|{angle}"] = total.astype(np.int16)

    np.savez_compressed(out / "t15_counts.npz", **totals, ids=ids)
    with (out / "angle_response.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- summary: does any model give a repeatable two-sided signal? ----
    def mean_of(model, cond, field):
        sel = [r for r in rows if r["model"] == model and r["condition"] == cond]
        return float(np.mean([r[field] for r in sel]))

    cond_names = [f"room_{a:+03d}" for a in angles] + ["basic", "black", "nearblack", "grey"]
    table = {}
    for model in ("A", "B"):
        table[model] = {}
        for cond in cond_names:
            table[model][cond] = {
                "dnp20_diff": round(mean_of(model, cond, "dnp20_diff"), 3),
                "dnp20_turn": round(mean_of(model, cond, "dnp20_turn"), 3),
                "dnp20_L": round(mean_of(model, cond, "dnp20_L"), 2),
                "dnp20_R": round(mean_of(model, cond, "dnp20_R"), 2),
                "dna02_L": round(mean_of(model, cond, "dna02_L"), 2),
                "dna02_R": round(mean_of(model, cond, "dna02_R"), 2),
                "dnpe017_R": round(mean_of(model, cond, "dnpe017_R"), 2),
                "vp_rate": round(mean_of(model, cond, "vp_rate"), 2),
                "desc_rate": round(mean_of(model, cond, "desc_rate"), 2),
            }

    verdict = {}
    for model in ("A", "B"):
        left = table[model]["room_-30"]["dnp20_turn"]
        right = table[model]["room_+30"]["dnp20_turn"]
        neg_angles = [table[model][f"room_{a:+03d}"]["dnp20_turn"] for a in (-30, -15)]
        pos_angles = [table[model][f"room_{a:+03d}"]["dnp20_turn"] for a in (15, 30)]
        verdict[model] = {
            "left_mean_turn": left, "right_mean_turn": right,
            "two_sided": bool(left < -0.05 and right > 0.05),
            "monotone_dn": bool(np.all(np.diff([table[model][f"room_{a:+03d}"]["dnp20_diff"]
                                               for a in angles]) > 0)),
            "signs": {f"{a:+03d}": (1 if table[model][f"room_{a:+03d}"]["dnp20_diff"] > 0 else
                                    (-1 if table[model][f"room_{a:+03d}"]["dnp20_diff"] < 0 else 0))
                      for a in angles},
            "left_negative_count": sum(v < 0 for v in neg_angles),
            "right_positive_count": sum(v > 0 for v in pos_angles),
        }

    summary = {
        "protocol": {"tics": TICS, "ms_per_tic": FRAME_MS, "warmup_ms": WARM_MS,
                     "retina_gain": "20*rgain", "initial_state": "identical snapshot per condition"},
        "conditions": cond_names,
        "table": table,
        "verdict": verdict,
        "totals_spikes": {k: int(v.sum()) for k, v in totals.items()},
        "group_sizes": {k: int(len(v)) for k, v in groups.items()},
    }
    write_json(out / "t15_summary.json", summary)
    print("T15 done:", verdict, flush=True)
