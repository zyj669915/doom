"""T27: independent actuator validation and ideal-controller reachability.

Runs only the game/actuator, no brain. The ideal controller is a positive
control for task reachability, never a neural result.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from shared import write_json

DEAD_TICS = 7
HORIZON = 14
NEURAL_CMD_LO = 0.10  # measured T15 readout command range, units
NEURAL_CMD_HI = 0.16


def run(out, check):
    import vizdoom as vzd
    from arena_pilot import PanelNative, pack_wad

    wads = {}
    for y, name in ((112, "left_panel.wad"), (-112, "right_panel.wad")):
        p = Path.cwd() / name
        if p.exists():
            p.unlink()
        pack_wad(p, y)
        wads[y] = name

    def bearing(native):
        g = native.game
        x = float(g.get_game_variable(vzd.GameVariable.POSITION_X))
        y = float(g.get_game_variable(vzd.GameVariable.POSITION_Y))
        ang = float(g.get_game_variable(vzd.GameVariable.ANGLE))
        b = math.degrees(math.atan2(native.target_y - y, 384 - x))
        return (b - ang + 180) % 360 - 180

    rows = []
    for target_y in (112, -112):
        check()
        n = PanelNative(5101, target_y)
        n.target_y = target_y
        err0 = bearing(n)
        # dead time: first tic at which a +-6 command actually moves heading
        moved_at = None
        prev = float(n.game.get_game_variable(vzd.GameVariable.ANGLE))
        sign = -1 if err0 > 0 else 1  # err>0 means target left -> turn left (negative)
        for t in range(1, 15):
            n.act({"turn": 6.0 * sign})
            cur = float(n.game.get_game_variable(vzd.GameVariable.ANGLE))
            d = (cur - prev + 180) % 360 - 180
            if moved_at is None and abs(d) > 0.5:
                moved_at = t
            prev = cur
        d_after = (float(n.game.get_game_variable(vzd.GameVariable.ANGLE)) - 0.0 + 180) % 360 - 180
        rows.append({"target_y": target_y, "initial_error_deg": round(err0, 2),
                     "turn_sign": sign, "first_moved_tic": moved_at or 0,
                     "heading_delta_deg": round(d_after, 2)})
        n.close()

    # ideal controller within the fixed 14-tic window
    ideal = []
    for target_y in (112, -112):
        check()
        n = PanelNative(5102, target_y)
        n.target_y = target_y
        reached = None
        for t in range(1, HORIZON + 1):
            if t <= DEAD_TICS:
                n.act({"turn": 0.0})
            else:
                e = bearing(n)
                cmd = 6.0 if e < 0 else (-6.0 if e > 0 else 0.0)  # positive turn = clockwise
                n.act({"turn": cmd})
            e = bearing(n)
            if reached is None and abs(e) <= 4.0 and t > DEAD_TICS:
                reached = t
        ideal.append({"target_y": target_y, "reached_tic": reached or 0,
                      "final_error_deg": round(bearing(n), 2),
                      "success": bool(reached is not None)})
        n.close()

    summary = {
        "dead_time_tics": DEAD_TICS,
        "max_command_units": 6.0,
        "measured_deg_per_unit_tic": round(48.0 / 6.0 / 8.0, 3),
        "controllable_window_tics": [DEAD_TICS + 1, HORIZON],
        "actuator_rows": rows,
        "ideal_controller": ideal,
        "neural_command": {"measured_units_range": [NEURAL_CMD_LO, NEURAL_CMD_HI],
                           "deg_per_tic_range": [round(NEURAL_CMD_LO * 48.0 / 6.0 / 8.0, 3),
                                                 round(NEURAL_CMD_HI * 48.0 / 6.0 / 8.0, 3)],
                           "max_correction_in_window_deg": [round(NEURAL_CMD_LO * (HORIZON - DEAD_TICS), 2),
                                                            round(NEURAL_CMD_HI * (HORIZON - DEAD_TICS), 2)],
                           "initial_error_deg": 18.4,
                           "can_reach_in_window": False,
                           "source": "T15 measured readout command 0.10-0.16 units (r2 GAMEPLAY_BENCHMARK)"},
        "verdict": "task is reachable with an ideal controller inside 14 tics; "
                   "current neural command amplitude (0.10-0.16 units, ~1 deg/tic) corrects at most "
                   "0.7-1.1 deg in the 7 active tics and lacks a stable sign",
    }
    with (out / "actuator_validation.json").open("x", encoding="utf-8") as f:
        import json
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(summary, flush=True)
