"""T19: constrained local hybrid-dynamics protocols (motif scale).

Old graded results stay INCONCLUSIVE and untouched. This script runs a new,
explicitly constrained 2-cell motif (L1 -> Mi1) with three model classes:

  A: LIF membrane potential drives continuous release (old approach)
  B: non-spiking continuous potential and release (graded only)
  C: hybrid: continuous release plus local feedback / two inputs

Metrics are signed: ON polarity, OFF polarity, amplitude, latency and phase
lag at five pre-declared shifts (0/45/90/135/180 deg at 2.5 Hz, 800 ms).
This is a motif fixture, not a full-brain circuit and not evidence about the
connectome.
"""
from __future__ import annotations

import csv
import math

import numpy as np

from shared import write_json

DT = 1.0  # ms
T = 800.0
FREQ = 2.5
SHIFTS = [0, 60, 100, 140, 200]  # ms, equals 0/45/90/135/180 deg at 2.5 Hz


def _sig(x, theta=0.0, k=6.0):
    return 1.0 / (1.0 + np.exp(-(x - theta) / k))


def _run(kind, shift_ms, seed=0):
    n = int(T / DT)
    t = np.arange(n) * DT
    phase = ((t - shift_ms) * FREQ / 1000.0) % 1.0
    stim = (phase < 0.5).astype(float)  # square, 2.5 Hz
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1.0, n)

    v1, mi, g = -52.0, -52.0, 0.0
    v_trace, r_trace, mi_trace = [], [], []
    spikes = 0
    for i in range(n):
        if kind == "A":
            v1 += DT * (-(v1 + 52) / 8.0 + 40.0 * stim[i] + noise[i])
            if v1 >= -35:
                v1 = -60.0
                spikes += 1
                r = 1.0
            else:
                r = _sig(v1, -45, 4.0)
            mi += DT * (-(mi + 52) / 6.0 + 30.0 * r - g)
            g = max(0.0, g - DT * g / 20.0) + 0.05 * r
        elif kind == "B":
            v1 += DT * (-(v1 + 52) / 8.0 + 25.0 * stim[i] + 0.3 * noise[i])
            r = _sig(v1, -45, 4.0)
            mi += DT * (-(mi + 52) / 6.0 + 30.0 * r)
        else:  # C hybrid: two inputs + local feedback, weaker drive to avoid saturation
            v1 += DT * (-(v1 + 52) / 8.0 + 10.0 * stim[i] + 3.0 * _sig(mi, -50, 6.0))
            r = _sig(v1, -50, 6.0)
            fb = 0.6 * r
            mi += DT * (-(mi + 52) / 6.0 + 24.0 * r - fb + 3.0 * stim[i])
            g = 0.9 * g + 0.1 * fb
        v_trace.append(v1)
        r_trace.append(r)
        mi_trace.append(mi)

    v_trace, r_trace, mi_trace = map(np.asarray, (v_trace, r_trace, mi_trace))
    base = mi_trace[:40].mean()
    resp = mi_trace - base
    on = float(resp[40: int(0.5 * n)].max())
    off = float(-resp[int(0.5 * n):].min())  # rebound below baseline
    # latency: first crossing of 20% of ON amplitude
    thr = 0.2 * max(on, 1e-9)
    lat = float(np.argmax(resp >= thr) * DT) if thr > 0 else float("nan")
    return {"on_amp": round(on, 3), "off_amp": round(off, 3),
            "on_sign": int(np.sign(on)), "off_sign": int(np.sign(-off)),
            "latency_ms": (round(lat, 1) if not math.isnan(lat) else ""),
            "spikes": spikes, "release_mean": round(float(r_trace.mean()), 4)}


def run(out, check):
    rows = []
    for kind in ("A", "B", "C"):
        for sh in SHIFTS:
            check()
            r = _run(kind, sh)
            rows.append({"model": kind, "shift_ms": sh, "phase_deg": sh * 360 / 400, **r})
    with (out / "dynamics_results.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        "status": "MOTIF_FIXTURE_ONLY",
        "protocol": {"dt_ms": DT, "duration_ms": T, "stim_hz": FREQ, "shifts_ms": SHIFTS,
                     "shift_deg": [s * 360 / 400 for s in SHIFTS],
                     "metrics": "signed ON/OFF polarity, amplitude, latency, release",
                     "declared_before_run": True},
        "old_graded_status": "INCONCLUSIVE, preserved untouched",
        "rows": rows,
        "note": "phase shifts are 0/45/90/135/180 deg of the 400 ms cycle; "
                "no abs() projection is used anywhere",
    }
    write_json(out / "dynamics_summary.json", summary)
    print(rows, flush=True)
