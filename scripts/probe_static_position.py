"""R21：固定相机、冻结脑图，仅离线探测静态方块位置，不提交游戏动作。"""
import argparse
from pathlib import Path

import numpy as np

from probe_visual_target import (ColourConnectome, DEFAULT_ROOT, EXPERIMENTS, FOV,
                                 RECORDED_BACKGROUND, advance_main, arena, contrast_input,
                                 digest, read_graph, read_json, write_json)
from r20_turn_runtime import AdaptiveTurnRuntime


def stimuli():
    with np.load(RECORDED_BACKGROUND, allow_pickle=False) as data:
        room = data['camera_rgb'][0]
    h, w = room.shape[:2]
    y, x = np.indices((h, w))
    f = w / (2 * np.tan(np.deg2rad(FOV / 2)))
    az = np.degrees(np.arctan(((w - 1) / 2 - x) / f))
    el = np.degrees(np.arctan(((h - 1) / 2 - y) / f))
    pattern = (128 + 24 * np.cos(az / 5) * np.cos(el / 4)).astype(np.uint8)
    backgrounds = {'flat': np.full_like(room, 128), 'texture': np.repeat(pattern[..., None], 3, axis=2), 'room': room}
    for name, bg in backgrounds.items():
        for angle in (None, 0, -10, 10, -20, 20, -30, 30, -15, 15, -25, 25):
            frame = bg.copy()
            if angle is not None:
                frame[(abs(az - angle) <= 5) & (abs(el) <= 5)] = 30
            yield dict(background=name, angle=angle), frame


def groups(net, runtime):
    graph, manifest = read_graph(DEFAULT_ROOT)
    cls = np.asarray(manifest['strings']['superclass'])[graph['neuron_superclass']]
    slots = runtime.base.indices
    return {'T4T5': runtime.ridx, 'VP': np.flatnonzero(cls == 'visual_projection'),
            'central': np.flatnonzero(cls == 'cb_intrinsic'), 'DN': np.asarray(net.dn),
            'DNa02': np.concatenate([slots['left'], slots['right']])}


def collect(net, runtime, ids, rgb, masks, steps):
    # 首帧即有目标，随后原样重复；两条 R20 分支输入相同，只批量模拟一次主网。
    parts = {name: [] for name in ids}
    for start in range(0, len(rgb), 6):
        x, mask = rgb[start:start+6], masks[start:start+6]
        state = net.state(len(x))
        g = np.repeat(runtime.grey, len(x), axis=1)
        neutral = runtime.grey.copy()
        drive = net.drive(x, visible=mask)
        lum = contrast_input(x, mask)
        for _ in range(steps):
            g = runtime._advance(g, lum)
            neutral = runtime._advance(neutral, np.full_like(lum[:1], .5))
            proxy = np.clip((np.maximum(g[runtime.gidx], 0) - np.maximum(neutral[runtime.gidx], 0)) * runtime.scale, -1, 1)
            state = advance_main(net, state, proxy, drive, runtime.ridx)
        for name, index in ids.items():
            parts[name].append(state[index].T.copy())
        print('已完成场景', start + len(x), '/', len(rgb), flush=True)
    features = {name: np.concatenate(values) for name, values in parts.items()}
    features['retina'] = rgb.reshape(len(rgb), -1)
    features['right_minus_left'] = np.diff(features['DNa02'].astype(float), axis=1)
    return features


def evaluate(features, cases):
    # 仅在平灰、纹理两个背景的 ±10/20/30 度上拟合；标签不进入神经仿真。
    angles = np.array([c['angle'] for c in cases], dtype=float)
    room = np.array([c['background'] == 'room' for c in cases])
    known = np.isin(abs(angles), [10, 20, 30])
    novel = np.isin(abs(angles), [15, 25])
    train = known & ~room
    splits = {'angle': novel & ~room, 'background': known & room, 'both': novel & room}
    report = {}
    for name, values in features.items():
        x = values.astype(float)
        x -= x[train].mean(axis=0)
        gram = x[train] @ x[train].T
        ridge = np.trace(gram) / len(gram) * .01
        pred = np.zeros(len(x))
        if ridge > 0:
            coef = np.linalg.solve(gram + ridge * np.eye(len(gram)), np.sign(angles[train]))
            pred = x @ (x[train].T @ coef)
        report[name] = {k: {'correct': int(np.sum(pred[m] * angles[m] > 0)), 'total': int(m.sum())}
                        for k, m in splits.items()}
        for row, score in zip(cases, pred):
            row.setdefault('probe', {})[name] = float(score)
    return report


def run(output, steps):
    net = ColourConnectome()
    scale = read_json(EXPERIMENTS / 'r20_turn_benchmark.json')['calibrated_turn_scale']
    runtime = AdaptiveTurnRuntime(net, scale)
    ids = groups(net, runtime)
    assert len(ids['DNa02']) == 2
    cases, inputs = [], []
    for case, frame in stimuli():
        cases.append(case)
        inputs.append(arena.project_views(net.directions, [(frame, np.array([0, 0, 0, 0, 0, FOV]))], 0))
    rgb, masks = map(np.stack, zip(*inputs))
    features = collect(net, runtime, ids, rgb, masks, steps)
    # 独立使用原版单场景 R20，核对批处理与参考抵消，不用公式推算实测转向。
    checks = []
    for i in (2, 3):
        runtime.reset()
        commands = [runtime.step(rgb[i], masks[i]) for _ in range(steps)]
        np.testing.assert_allclose(runtime.state[ids['DNa02'], 0], features['DNa02'][i], rtol=1e-4, atol=1e-9)
        checks.append(dict(case=i, max_abs_turn=max(abs(c['turn']) for c in commands),
                           final=commands[-1]['turn_diagnostics']))
    for case, value in zip(cases, features['right_minus_left'][:, 0]):
        case['raw_right_minus_left'] = float(value)
    scores = evaluate(features, cases)
    np.savez_compressed(output / 'states.npz', **features, **{'ids_' + k: v for k, v in ids.items()})
    return dict(status='COMPLETE', brain_training_steps=0, steps=steps, fov=FOV, positive='left',
                stimulus='10 degree dark square; None means no overlay', background_sha256=digest(RECORDED_BACKGROUND),
                fit='ridge sign probe, flat + texture, +/-10,20,30; excludes center and absent',
                scores=scores, runtime_checks=checks, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('步数必须为正')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        result = run(args.output, args.steps)
        write_json(args.output / 'report.json', result)
        print(result['scores'])
    except Exception as exc:
        write_json(args.output / 'report.json', dict(status='FAILED', error=str(exc)))
        raise
