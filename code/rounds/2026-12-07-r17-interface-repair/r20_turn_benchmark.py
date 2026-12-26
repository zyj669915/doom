"""Calibrate and test only the adaptive turn range on separate optical replays."""
import argparse
from pathlib import Path

import numpy as np

from hybrid_runtime import GradedT4T5Runtime
from r18_acceptance import ColourConnectome, DT, digest, named, phase_validation, retinal_frame, write_json
from r19_motion_audit import compute, read_json


PRELUDE, MOTION, TAIL = 20, 40, 40
CALIBRATION_PEAK = 0.80
CALIBRATION = tuple((phase, side, speed, 1.0) for phase in (3, 18) for speed in (45, 90) for side in (-1, 1))
HELD_OUT = (
    *((phase, side, speed, 1.0) for phase in (7, 16, 26) for speed in (30, 120) for side in (-1, 1)),
    *((12, side, 30, 0.55) for side in (-1, 1)),
)


def load_views(source):
    with np.load(source, allow_pickle=False) as data:
        return list(zip(data['images'], data['cameras'], strict=True)), data['pose']


def stimulus(views, pose, directions, case, *, tail=True):
    phase, side, speed, contrast = case
    shifts = phase + side * speed * DT * np.arange(MOTION)
    check = phase_validation(views, pose, shifts)
    if not check['pass_guard']:
        raise ValueError(f'Rendered phase check failed for {case}')
    if tail:
        shifts = np.r_[np.repeat(shifts[0], PRELUDE), shifts, np.repeat(shifts[-1], TAIL)]
    unique_shifts, indices = np.unique(shifts, return_inverse=True)
    fields = [retinal_frame(views, pose, directions, shift) for shift in unique_shifts]
    rgb, mask = (np.stack(values)[indices] for values in zip(*fields, strict=True))
    if contrast != 1:
        mean = rgb[mask].mean(axis=0)
        rgb = (mean + contrast * (rgb - mean)).astype(np.float32)
    return rgb, mask, check


def replay(net, runtime, views, pose, cases, *, tail):
    results = []
    for start in range(0, len(cases), 5):
        trials, checks = [], []
        for case in cases[start:start + 5]:
            rgb, mask, check = stimulus(views, pose, net.directions, case, tail=tail)
            trials.append((str(case), case[1], rgb, mask, None))
            checks.append(check)
        traces = compute(net, runtime, None, trials, isolate=False)
        for i, case in enumerate(cases[start:start + 5]):
            results.append(dict(case=list(case), phase_check=checks[i],
                                raw_r18=traces['observed']['biological'][i].tolist(),
                                raw_adaptive=traces['adaptive_reference']['biological'][i].tolist()))
        print(f'Replayed {len(results)}/{len(cases)} {"held-out" if tail else "calibration"} cases', flush=True)
    return results


def metrics(raw, scale, side):
    request = -np.asarray(raw) / scale
    command = np.clip(request, -1, 1)
    moving = command[PRELUDE:PRELUDE+MOTION]
    late = command[-10:]
    return dict(moving_command_mean=float(moving.mean()), moving_sign_correct=bool(moving.mean() * side > 0),
                static_start_peak=float(np.abs(command[:PRELUDE]).max()),
                moving_overrange_steps=int(np.sum(np.abs(request[PRELUDE:PRELUDE+MOTION]) >= 1)),
                moving_requested_yaw_sum_deg=float(15 * moving.sum()),
                last_10_command_peak=float(np.abs(late).max()),
                last_10_yaw_budget_deg=float(15 * np.abs(late).sum()),
                unclipped_peak=float(np.abs(request).max()))


def run(source, output):
    if output.exists():
        raise FileExistsError(output)
    views, pose = load_views(source)
    net = ColourConnectome()
    runtime = GradedT4T5Runtime(net)
    calibration = replay(net, runtime, views, pose, CALIBRATION, tail=False)
    peak = max(abs(value) for case in calibration for value in case['raw_adaptive'])
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError('Invalid or silent calibration response')
    scale = peak / CALIBRATION_PEAK
    original = read_json(named.HERE / 'data' / 'named_calibration_v2.json')['modes']['biological']['turn_scale']
    held_out = replay(net, runtime, views, pose, HELD_OUT, tail=True)
    for t in held_out:
        side = t['case'][1]
        t['r18'] = metrics(t['raw_r18'], original, side)
        t['r19'] = metrics(t['raw_adaptive'], original, side)
        t['r20'] = metrics(t['raw_adaptive'], scale, side)
    write_json(output, dict(scope='offline replay of one recorded stripe arena, with disjoint stimulus settings',
                            training_steps=0, recorded_views_sha256=digest(source), original_turn_scale=original,
                            calibrated_turn_scale=scale, calibration_rule='max absolute calibration signal / 0.80',
                            windows=dict(prelude=PRELUDE, moving=MOTION, tail=TAIL, seconds_per_step=DT),
                            calibration=calibration, held_out=held_out))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
