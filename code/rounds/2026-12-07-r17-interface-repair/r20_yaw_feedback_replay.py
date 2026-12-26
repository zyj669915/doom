"""Stress-test the feedback sign with an ideal yaw actuator and saved Doom views."""
import argparse
from pathlib import Path

import numpy as np

from r18_acceptance import DT, ColourConnectome, digest, retinal_frame, write_json
from r19_motion_audit import read_json
from r20_turn_benchmark import load_views
from r20_turn_runtime import AdaptiveTurnRuntime


def run(source, calibration, output):
    if output.exists():
        raise FileExistsError(output)
    scale = read_json(calibration)['calibrated_turn_scale']
    views, pose = load_views(source)
    net = ColourConnectome()
    runtime = AdaptiveTurnRuntime(net, scale)
    steps = np.r_[np.zeros(15), np.ones(30), np.zeros(45)]
    traces = []
    for direction in (-1, 1):
        imposed_yaw = 5.0 + np.cumsum(steps) * direction * 60 * DT
        for label, range_scale in (('r19', runtime.base.decoder.cal['turn_scale']), ('r20', scale)):
            runtime.turn_scale = float(range_scale)
            runtime.reset()
            yaw = 0.0
            rows = []
            for world in imposed_yaw:
                heading_before = yaw
                relative = world - heading_before
                rgb, mask = retinal_frame(views, pose, net.directions, relative)
                cmd = runtime.step(rgb, mask)
                delta = 15.0 * cmd['turn']
                yaw += delta
                rows.append(dict(world=float(world), view_shift=float(relative), yaw_before=heading_before,
                                 turn_command=cmd['turn'], ideal_yaw_change=delta, yaw_after=yaw))
            simulated_movement = float(sum(r['ideal_yaw_change'] for r in rows[15:45]))
            traces.append(dict(arm=label, direction=direction, simulated_moving_yaw=simulated_movement,
                               simulated_direction_correct=bool(simulated_movement * direction > 0),
                               moving_saturated=sum(abs(r['turn_command']) >= 1 for r in rows[15:45]),
                               stationary_before_yaw=float(sum(abs(r['ideal_yaw_change']) for r in rows[:15])),
                               late_tail_abs_yaw=float(sum(abs(r['ideal_yaw_change']) for r in rows[-10:])),
                               rows=rows))
            print(label, direction, simulated_movement, traces[-1]['late_tail_abs_yaw'], flush=True)
    write_json(output, dict(scope='offline optical feedback, ideal yaw only, no engine action or translation',
                            source_views_sha256=digest(source), calibration_sha256=digest(calibration),
                            stimulus_speed_deg_s=60, model_seconds_per_step=DT, trials=traces))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.calibration, args.output)
