"""Compare R18/R19/R20 on actual, noncombat ViZDoom movement."""
import argparse
from pathlib import Path
import os

import numpy as np

from closed_loop import await_closed_engine, visible_vizdoom_processes
from hybrid_runtime import GradedT4T5Runtime
from r18_acceptance import HERE, ColourConnectome, arena, capture_views, digest, new_arena, provenance, write_json
from r19_motion_audit import read_json
from r20_turn_benchmark import MOTION, PRELUDE, stimulus
from r20_turn_runtime import AdaptiveTurnRuntime


ARM_NAMES = ('r18', 'r19', 'r20')


def case_result(rows, direction, optic):
    result = dict(steps=len(rows), cumulative_yaw=float(sum(row['dyaw'] for row in rows)),
                  saturated_steps=sum(abs(row['before_clip']) >= 1 for row in rows),
                  total_movement=float(sum(row['dx'] for row in rows)))
    if optic:
        motion = rows[PRELUDE:PRELUDE + MOTION]
        yaw = sum(row['dyaw'] for row in motion)
        signed_commands = np.array([row['submitted'][0] for row in motion])
        largest = float(np.abs(signed_commands).max())
        result.update(visual_direction=direction, movement_yaw=float(yaw), direction_correct=bool(direction * yaw > 0),
                      moving_peak_abs_command=largest,
                      moving_saturated_steps=sum(abs(row['submitted'][0]) >= 1 for row in motion),
                      prelude_abs_yaw=float(sum(abs(row['dyaw']) for row in rows[:PRELUDE])),
                      late_tail_abs_yaw=float(sum(abs(row['dyaw']) for row in rows[-10:])))
    return result


def trial(root, net, runtime, layout, condition, *, playback=None, direction=0):
    root.mkdir(exist_ok=False)
    runtime.reset()
    a = new_arena(layout, root / 'maps', stripe=playback is not None)
    poses = [a.pose().tolist()]
    observations, masks, actual_observations, rows = [], [], [], []
    first = None
    try:
        steps = len(playback[0]) if playback is not None else 40
        for i in range(steps):
            scan_start = a.pose()
            if playback is not None:
                rgb, mask = playback[0][i], playback[1][i]
            else:
                rgb, stats = arena.sweep(a, net.directions)
                mask = np.asarray(stats['visible_mask'], dtype=bool)
            actual_observations.append(rgb)
            if first is None:
                first = (rgb.copy(), mask.copy())
            if condition == 'frozen':
                rgb, mask = first
            observations.append(rgb)
            masks.append(mask)
            command = runtime.step(rgb, mask)
            submitted = runtime.action(command)[:2]
            if condition == 'disabled':
                submitted = np.zeros_like(submitted)
            pose_before = a.pose()
            a.act(submitted)
            pose_after = a.pose()
            poses.append(pose_after.tolist())
            diagnostics = command.get('turn_diagnostics')
            raw = command['raw']
            before_clip = (diagnostics['before_clip'] if diagnostics is not None else
                           -(raw['right'] - raw['left']) / runtime.base.decoder.cal['turn_scale'])
            rows.append(dict(step=i, observed_raw=command['raw'], turn=float(command['turn']),
                             before_clip=before_clip,
                             turn_diagnostics=diagnostics, submitted=submitted.tolist(),
                             dx=float(np.linalg.norm(pose_after[:2] - pose_before[:2])),
                             dyaw=float(arena.wrap(pose_after[2] - pose_before[2])),
                             scan_dyaw=float(arena.wrap(pose_before[2] - scan_start[2])),
                             pose_before=pose_before.tolist(), pose_after=pose_after.tolist()))
    finally:
        a.close()
        await_closed_engine()
    result = case_result(rows, direction, optic=playback is not None)
    result.update(actual_runtime=type(runtime).__name__, condition=condition, training_steps=0,
                  input_source='rendered optic playback' if playback is not None else 'live Doom panorama',
                  initial_pose=poses[0], map_sha256=digest(root / 'maps' / f'{layout.name}.wad'))
    write_json(root / 'report.json', result | {'rows': rows})
    np.savez_compressed(root / 'raw.npz', input_rgb=np.asarray(observations), input_mask=np.asarray(masks),
                        observed_rgb=np.asarray(actual_observations), pose=np.asarray(poses),
                        commands=np.asarray([r['submitted'] for r in rows]))
    return result


def run(output, calibration_file, suite):
    calibration = read_json(calibration_file)
    if calibration['training_steps'] != 0:
        raise ValueError('Expected a turn-range calibration with no training')
    scale = float(calibration['calibrated_turn_scale'])
    output.mkdir(parents=True, exist_ok=False)
    lock = HERE / 'r17_vizdoom_run.lock'
    owned = False
    report = dict(status='RUNNING', suite=suite, training_steps=0, calibrated_turn_scale=scale, trials=[])
    try:
        with lock.open('x', encoding='utf-8') as handle:
            owned = True
            handle.write(str(os.getpid()))
        if visible_vizdoom_processes():
            raise RuntimeError('A ViZDoom process is already visible')
        net = ColourConnectome()
        manifest = provenance(net)
        inputs = [calibration_file, Path(__file__), HERE / 'r20_turn_runtime.py',
                  HERE / 'r20_turn_benchmark.py', HERE / 'r19_motion_audit.py']
        manifest['files'].update({str(path.resolve()): digest(path) for path in inputs})
        runtimes = dict(r18=GradedT4T5Runtime(net), r19=AdaptiveTurnRuntime(net), r20=AdaptiveTurnRuntime(net, scale))
        manifest['model_classes'] = {arm: type(runtime).__name__ for arm, runtime in runtimes.items()}
        manifest['actual_turn_scales'] = {'r18': runtimes['r18'].base.decoder.cal['turn_scale'],
                                          'r19': runtimes['r19'].turn_scale, 'r20': runtimes['r20'].turn_scale}
        write_json(output / 'provenance.json', manifest)

        def collect(tag, arm, layout, condition='normal', **kwargs):
            record = trial(output / tag, net, runtimes[arm], layout, condition, **kwargs)
            report['trials'].append(record | {'path': tag, 'arm': arm})
            write_json(output / 'report.json', report)
            print(tag, record, flush=True)

        if suite in ('all', 'optics'):
            layout = arena.Layout('stripe', 2020, 0, target=False)
            a = new_arena(layout, output / 'replay_map', stripe=True)
            try:
                views, pose = capture_views(a)
            finally:
                a.close()
                await_closed_engine()
            for side in (-1, 1):
                for speed, contrast in ((30, 0.55), (120, 1.0)):
                    rgb, mask, phase_check = stimulus(views, pose, net.directions, (4, side, speed, contrast))
                    tag = f'd{side}_s{speed}'
                    write_json(output / f'{tag}_phase.json', phase_check)
                    for arm in ARM_NAMES:
                        collect(f'{tag}_{arm}', arm, layout, playback=(rgb, mask), direction=side)
        if suite in ('all', 'closed-loop'):
            layout = arena.Layout('left', 1818, 100)
            for arm in ARM_NAMES:
                collect(f'closed_{arm}', arm, layout)
            for condition in ('frozen', 'disabled'):
                collect(f'closed_r20_{condition}', 'r20', layout, condition)
        report['status'] = 'COMPLETE_DATA_COLLECTION'
    except BaseException as exc:
        report['status'] = 'BLOCKED_OR_FAILED'
        report['error'] = str(exc)
        raise
    finally:
        if owned:
            lock.unlink()
        write_json(output / 'report.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--calibration', type=Path, default=HERE / 'r20_turn_benchmark.json')
    parser.add_argument('--suite', choices=('all', 'optics', 'closed-loop'), default='all')
    args = parser.parse_args()
    run(args.output, args.calibration, args.suite)
