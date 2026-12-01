"""T26: offline neural-information audit on the captured traces.

No new simulation. Uses T22 per-cell membrane and spike traces for
visual_projection and descending cells. Two conditions only (+30/-30), so any
"decoder" here is descriptive; we do not fit a readout unless a signal passes
the pre-declared bar (|dV| >= 1 mV or spike-rate ratio >= 2 with nonzero counts).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shared import write_json

FEATURE_BAR_MV = 1.0


def run(out, check):
    f = np.load(Path(r"D:\doom\diagnostics\2026-11-30-visual-dynamics-r3\runs\t22_working_point\t22_features.npz"))
    vp_idx, ids_vp = f["vp_idx"], f["ids_vp"]
    keys = ["room_+30", "room_-30", "black_+00"]
    dV_vp = f["dV_vp"]
    dV_desc = f["dV_desc"]
    summary = {"conditions": keys, "vp_cells": int(len(vp_idx)),
               "bars": {"dV_mV": FEATURE_BAR_MV, "spike_ratio": 2.0}}

    # membrane statistics
    v30 = f["V_room_+30"]; vm30 = f["V_room_-30"]; vbk = f["V_black_+00"]
    dV = v30.mean(0) - vm30.mean(0)
    summary["vp_membrane"] = {
        "abs_dV_mean": round(float(np.abs(dV).mean()), 4),
        "abs_dV_p95": round(float(np.percentile(np.abs(dV), 95)), 4),
        "abs_dV_max": round(float(np.abs(dV).max()), 4),
        "cells_over_1mV": int((np.abs(dV) >= FEATURE_BAR_MV).sum()),
        "cells_over_0.1mV": int((np.abs(dV) >= 0.1).sum()),
        "temporal_std_mean": round(float(v30.std(0).mean()), 4),
        "black_vs_plus30_mV": round(float(v30.mean() - vbk.mean()), 4),
    }

    # spikes
    c30 = f["counts_room_+30"].sum(0); cm30 = f["counts_room_-30"].sum(0); cb = f["counts_black_+00"].sum(0)
    ratio = (c30 + 1) / (cm30 + 1)
    summary["vp_spikes"] = {
        "spiking_cells_plus30": int((c30 > 0).sum()), "spiking_cells_minus30": int((cm30 > 0).sum()),
        "total_plus30": int(c30.sum()), "total_minus30": int(cm30.sum()), "total_black": int(cb.sum()),
        "max_count_ratio": round(float(max(ratio.max(), (1 / ratio).max())), 3),
        "cells_with_both_and_ratio_ge2": int((((c30 > 0) & (cm30 > 0)) & ((ratio >= 2) | (ratio <= 0.5))).sum())
    }

    d30 = f["counts_desc_room_+30"].sum(0); dm30 = f["counts_desc_room_-30"].sum(0)
    summary["descending_spikes"] = {"total_plus30": int(d30.sum()), "total_minus30": int(dm30.sum()),
                                    "cells_spiking": int(((d30 + dm30) > 0).sum()),
                                    "max_single_cell": int(max(d30.max(), dm30.max()))}
    summary["descending_membrane"] = {"abs_dV_mean": round(float(np.abs(dV_desc).mean()), 4),
                                      "abs_dV_max": round(float(np.abs(dV_desc).max()), 4),
                                      "cells_over_1mV": int((np.abs(dV_desc) >= FEATURE_BAR_MV).sum())}

    summary["decision"] = {
        "usable_position_signal": bool((np.abs(dV) >= FEATURE_BAR_MV).mean() >= 0.01
                                        or (((c30 > 0) & (cm30 > 0)) & ((ratio >= 2) | (ratio <= 0.5))).sum() >= 10),
        "readout_fit_started": False,
        "reason": "only 3/9203 vp cells exceed 1 mV (0.03%), spike totals 49 vs 46, black 42; bar is 1% of cells or 10 selective cells; fitting would overfit 2 conditions",
        "left_right": "not separable: mean |dV| 0.0054 mV, p95 0.028 mV",
    }
    write_json(out / "neural_information.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)

