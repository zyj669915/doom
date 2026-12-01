"""T17: closed-loop gate.

T15 found no two-sided direction separation (DNp20 differential positive for
every bearing, including black). Per the task rules the existing turn gain
must not be re-tuned, so no closed-loop control run is started here.

What is still delivered: a regression test that the actuator sign convention
(turn command -> heading change) is correct, independent of the brain.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from shared import write_json

def run(out, check):
    import vizdoom as vzd
    from arena_pilot import PanelNative, pack_wad

    wad = Path.cwd() / "left_panel.wad"
    if wad.exists():
        wad.unlink()
    pack_wad(wad, 112)

    rows = []
    for turn in (-6, -3, 0, 3, 6):
        check()
        native = PanelNative(5001, 112)
        # The panel room ignores input for the first 7 tics after new_episode
        # (episode warm-up); measure the actuator only after that dead time.
        for _ in range(7):
            native.act({"turn": 0.0})
        before = float(native.game.get_game_variable(vzd.GameVariable.ANGLE))
        for _ in range(8):
            native.act({"turn": float(turn)})
        after = float(native.game.get_game_variable(vzd.GameVariable.ANGLE))
        delta = (after - before + 180) % 360 - 180
        rows.append({"turn_cmd": turn, "heading_before": round(before, 3),
                     "heading_after": round(after, 3), "delta_deg": round(delta, 3)})
        native.close()

    x = np.asarray([r["turn_cmd"] for r in rows], float)
    y = np.asarray([r["delta_deg"] for r in rows], float)
    slope, intercept = np.polyfit(x, y, 1)
    summary = {
        "closed_loop": "NOT RUN",
        "reason": "T15: no two-sided DNp20 direction separation; existing turn gain is not re-tuned",
        "actuator": {"samples": rows, "slope_deg_per_unit": round(float(slope), 4),
                     "intercept_deg": round(float(intercept), 4),
                     "sign_ok": bool(slope > 0), "monotone": bool(np.all(np.diff(y[x > 0]) > 0))},
    }
    write_json(out / "actuator_test.json", summary)
    print(summary, flush=True)
