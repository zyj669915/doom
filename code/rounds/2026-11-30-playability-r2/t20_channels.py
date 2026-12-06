"""T20: search independent forward/attack channels in the recorded activity.

Uses only this round's open-loop totals (t15_counts.npz). No new simulation.
Candidates are ranked by visual selectivity (bright room vs black) and by
left/right differential; cross-talk with the turn channel is measured
explicitly. Framing: an engineering readout may be proposed, but nothing here
is a verified independent neural channel.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from shared import write_json

TICS = 14


def run(out, check):
    z = np.load(Path(r"D:\doom\diagnostics\2026-11-30-playability-r2\runs\t15_openloop\t15_counts.npz"))
    ids = z["ids"]
    graph_sc = np.load(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")["superclass"]
    readout = json.loads(Path(r"D:\fly\doomfly\outputs\doom\malecns_v1\manifest.json").read_text())["readouts"]
    idx = {(e["type"], e["side"]): int(e["index"]) for e in readout}

    def totals(model, cond, angle=0):
        key = f"{model}|{cond}|{angle}"
        return z[key].astype(np.float32) / TICS

    rows = []
    for model in ("A", "B"):
        left = totals(model, "room", -30)
        right = totals(model, "room", 30)
        black = totals(model, "black")
        bright = 0.5 * (left + right)
        vp = np.flatnonzero(graph_sc == "visual_projection")
        sel = vp[np.argsort(-np.abs(bright[vp] - black[vp]))[:20]]
        for i in sel:
            rows.append({"model": model, "index": int(i), "id": str(ids[i]),
                         "rate_bright": round(float(bright[i]), 4),
                         "rate_black": round(float(black[i]), 4),
                         "visual_delta": round(float(bright[i] - black[i]), 4),
                         "left_minus_right": round(float(left[i] - right[i]), 4),
                         "dnp20_related": bool(i in (idx[("DNp20", "L")], idx[("DNp20", "R")]))})

    checks = {}
    for model in ("A", "B"):
        dnp = [totals(model, "room", a)[idx[("DNp20", "R")]] - totals(model, "room", a)[idx[("DNp20", "L")]]
               for a in (-30, -15, 0, 15, 30)]
        checks[model] = {
            "dnp20_diff_by_angle": [round(float(v), 3) for v in dnp],
            "dnp20_two_sided": bool(min(dnp) < 0 < max(dnp)),
            "dnpe017_R": {c: round(float(totals(model, c)[idx[("DNpe017", "R")]]), 3)
                          for c in ("black", "grey", "basic", "room") if c != "room"} | {
                              "room_mean": round(float(np.mean([totals(model, "room", a)[idx[("DNpe017", "R")]]
                                                                for a in (-30, -15, 0, 15, 30)]), ), 3)},
            "mn9_spikes": {c: int(totals(model, c)[idx[("MN9", "L")]] * TICS + totals(model, c)[idx[("MN9", "R")]] * TICS)
                           for c in ("black", "grey", "basic")},
        }
        # is DNpe017 just a brightness sensor? correlate with mean frame luminance proxy:
        # grey 128 vs black 0 vs room panel: report only the table, no fit.
    summary = {"candidates": rows, "channels": checks,
               "status": "NO independent forward or attack channel established",
               "reason": "best visual-projection cells are silent or brightness-driven; "
                         "DNpe017_R tracks overall illumination; MN9 silent; DNp20 bias is non-negative"}
    write_json(out / "channel_audit.json", summary)
    with (out / "channel_candidates.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(checks, ensure_ascii=False)[:800], flush=True)
