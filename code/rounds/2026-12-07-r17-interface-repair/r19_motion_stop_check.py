"""Test motion onset/offset with recorded Doom frames and a frozen decoder."""
import argparse
from pathlib import Path

import numpy as np

from r19_motion_audit import compute, load_trials, read_json
from r18_acceptance import ColourConnectome, MODES, digest, groups_for, named, write_json
from hybrid_runtime import GradedT4T5Runtime


STATIC_PRELUDE = 20
STATIC_TAIL = 40


def with_static_ends(values):
    return np.concatenate([np.repeat(values[:1], STATIC_PRELUDE, axis=0), values,
                           np.repeat(values[-1:], STATIC_TAIL, axis=0)])


def run(optics, output):
    trials = []
    for tag, direction, rgb, mask, expected in load_trials(optics):
        if tag.startswith('optic_p10_') and direction:
            trials.append((tag, direction, with_static_ends(rgb), with_static_ends(mask), expected))
    if len(trials) != 4:
        raise ValueError('Expected both speeds and directions at phase 10')
    net = ColourConnectome()
    traces = compute(net, GradedT4T5Runtime(net), groups_for(net), trials, isolate=False)
    calibration = read_json(named.HERE / 'data' / 'named_calibration_v2.json')
    scales = {mode: calibration['modes'][mode]['turn_scale'] for mode in MODES}
    report = dict(scope='offline turn-only replay of recorded frames with held first and final frames',
                  training_steps=0, prelude_steps=STATIC_PRELUDE, tail_steps=STATIC_TAIL,
                  base_audit_sha256=digest(Path(__file__).with_name('r19_motion_audit.py')), conditions={})
    for arm, readouts in traces.items():
        report['conditions'][arm] = {}
        for mode, states in readouts.items():
            report['conditions'][arm][mode] = []
            for state, (tag, direction, rgb, _, _) in zip(states, trials, strict=True):
                command = np.clip(-state / scales[mode], -1, 1)
                moving = command[STATIC_PRELUDE:len(rgb)-STATIC_TAIL]
                tail = command[-STATIC_TAIL:]
                record = dict(trial=tag, direction=direction, max_abs_static_start=float(np.abs(command[:STATIC_PRELUDE]).max()),
                              motion_mean=float(moving.mean()), correct_motion=bool(moving.mean() * direction > 0),
                              motion_saturated=int(np.sum(np.abs(moving) >= 1)), max_abs_last_10=float(np.abs(tail[-10:]).max()),
                              final_command=float(tail[-1]), command=command.tolist())
                report['conditions'][arm][mode].append(record)
    write_json(output, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optics', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    run(args.optics, args.output)
