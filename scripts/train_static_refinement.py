"""R24：冻结上游局部代理的迭代重线性化；不是 BPTT 或精确循环网梯度。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix


TRAIN_ANGLES = (None, 0, -5, 5, -8, 8, -12, 12, -20, 20, -30, 30)
HELD_ANGLES = (-6, 6, -10, 10, -16, 16)
LOW, HIGH = .1, 4.
METHOD = ('Frozen upstream and previous state, final neural substep local Jacobian; '
          'full recurrent replay after every fit; NOT BPTT, NOT exact recurrent gradient')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def save_npz(path, **data):
    temp = path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, **data)
    temp.replace(path)
    save_json(path.with_suffix('.sha256.json'), {'sha256': sha(path)})


def load_npz(path):
    record = json.loads(path.with_suffix('.sha256.json').read_text(encoding='utf-8'))
    if sha(path) != record['sha256']:
        raise ValueError(f'Checkpoint SHA256 mismatch: {path}')
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def case_specs():
    result = [dict(background=bg, angle=a, split='train')
              for bg in ('flat', 'texture', 'room') for a in TRAIN_ANGLES]
    result += [dict(background=bg, angle=a, split='held_angle')
               for bg in ('flat', 'texture', 'room') for a in HELD_ANGLES]
    result += [dict(background='room_mirror', angle=a, split='held_mirror')
               for a in (None, 0, *HELD_ANGLES)]
    return result


def project(net, cases):
    from probe_static_position import stimuli, arena, FOV
    backgrounds = {c['background']: frame for c, frame in stimuli() if c['angle'] is None}
    backgrounds['room_mirror'] = backgrounds['room'][:, ::-1].copy()
    inputs = []
    for case in cases:
        frame = backgrounds[case['background']].copy()
        h, w = frame.shape[:2]
        y, x = np.indices((h, w))
        focal = w / (2 * np.tan(np.deg2rad(FOV / 2)))
        az = np.degrees(np.arctan(((w - 1) / 2 - x) / focal))
        el = np.degrees(np.arctan(((h - 1) / 2 - y) / focal))
        if case['angle'] is not None:
            frame[(abs(az - case['angle']) <= 5) & (abs(el) <= 5)] = 30
        inputs.append(arena.project_views(net.directions,
                      [(frame, np.array([0, 0, 0, 0, 0, FOV]))], 0))
    return tuple(map(np.stack, zip(*inputs)))


def pair_indices(cases):
    return [(i, j) for i, c in enumerate(cases) if c['angle'] is not None and c['angle'] > 0
            for j, d in enumerate(cases)
            if d['background'] == c['background'] and d['angle'] == -c['angle']
            and d['split'] == c['split']]


def fit_increment(jac, turn, gain, cases, center_weight=12., pair_weight=4., ridge=1e-8):
    train = np.array([c['split'] == 'train' for c in cases])
    target = np.array([0. if c['angle'] is None else c['angle'] / 60 for c in cases])
    weights = np.array([center_weight if c['angle'] in (None, 0) else 1. for c in cases])
    a = jac[train] * np.sqrt(weights[train, None])
    b = (turn - target)[train] * np.sqrt(weights[train])
    pairs = [(i, j) for i, j in pair_indices(cases) if train[i] and train[j]]
    if pairs:
        a = np.vstack([a, np.array([jac[i] + jac[j] for i, j in pairs]) * np.sqrt(pair_weight)])
        b = np.r_[b, np.array([turn[i] + turn[j] for i, j in pairs]) * np.sqrt(pair_weight)]
    normalizer = len(b)

    def loss(delta):
        e = a @ delta + b
        return (float(e @ e / normalizer + ridge * (delta @ delta)),
                2 * (a.T @ e / normalizer + ridge * delta))

    result = minimize(loss, np.zeros(len(gain)), jac=True, method='L-BFGS-B',
                      bounds=list(zip(LOW - gain, HIGH - gain)),
                      options={'maxiter': 1500, 'maxcor': 20, 'ftol': 1e-13, 'gtol': 1e-10})
    new_gain = np.clip(gain + result.x, LOW, HIGH)
    change = new_gain - gain
    predicted = turn + jac @ change
    # 独立逐行盒约束区间只是必要条件，不代表所有目标可同时达到，更不是全网可达证明。
    lo_delta, hi_delta = LOW - gain, HIGH - gain
    lower = turn + np.minimum(jac * lo_delta, jac * hi_delta).sum(axis=1)
    upper = turn + np.maximum(jac * lo_delta, jac * hi_delta).sum(axis=1)
    outside = (target < lower - .001) | (target > upper + .001)
    return new_gain, dict(method=METHOD, optimizer_success=bool(result.success),
        optimizer_message=str(result.message), iterations=int(result.nit), objective=float(result.fun),
        target_turn=target.tolist(), proxy_turn=predicted.tolist(),
        proxy_independent_box_min=lower.tolist(), proxy_independent_box_max=upper.tolist(),
        proxy_unreachable_train_indices=np.flatnonzero(outside & train).tolist(),
        reachability_note='Only frozen local proxy bounds; not full-network reachability certification',
        at_lower=int(np.sum(new_gain <= LOW + 1e-6)), at_upper=int(np.sum(new_gain >= HIGH - 1e-6)),
        gain_rms_increment=float(np.sqrt(np.mean(change ** 2))))


def replay_batch(net, rt, dst, src, original, rows, cols, gain, rgb, mask, steps):
    from probe_visual_target import contrast_input
    from r18_acceptance import NEURAL_SUBSTEPS
    delta = csr_matrix((original * (gain - 1), (rows, src[cols])),
                       shape=(len(dst), net.n), dtype=np.float32)
    h = net.state(len(rgb))
    drive = net.drive(rgb, visible=mask)
    lum = contrast_input(rgb, mask)
    graded = np.repeat(rt.grey, len(rgb), axis=1)
    neutral = rt.grey.copy()
    history = []
    for step in range(steps):
        graded = rt._advance(graded, lum)
        neutral = rt._advance(neutral, np.full_like(lum[:1], .5))
        proxy = np.clip((np.maximum(graded[rt.gidx], 0) - np.maximum(neutral[rt.gidx], 0)) * rt.scale, -1, 1)
        for substep in range(NEURAL_SUBSTEPS):
            h[rt.ridx] = proxy
            z = net.W @ h
            z[dst] += delta @ h
            z += drive
            if step == steps - 1 and substep == NEURAL_SUBSTEPS - 1:
                # 真正最后一次更新的局部偏导：冻结更新前状态，不传播时间或上游梯度。
                frozen_source = h[src].T.copy()
                slope = net.alpha * (1 - np.tanh(z[dst].astype(float)) ** 2)
            h = (1 - net.alpha) * h + net.alpha * np.tanh(z)
        history.append(h[dst].T.copy())
    return dict(source_state=h[src].T.copy(), DNa02=h[dst].T.copy(),
                frozen_source=frozen_source, local_slope=slope.T,
                history=np.stack(history))


def collect(directory, net, rt, dst, src, original, rows, cols, gain, rgb, mask, steps):
    directory.mkdir(exist_ok=True)
    context = array_sha(gain, rgb, mask, np.array([steps]))
    batches = []
    for start in range(0, len(rgb), 6):
        path = directory / f'batch_{start:03d}.npz'
        if path.exists():
            data = load_npz(path)
            if str(data['context']) != context:
                raise ValueError(f'Replay context mismatch: {path}')
        else:
            data = replay_batch(net, rt, dst, src, original, rows, cols, gain,
                                rgb[start:start+6], mask[start:start+6], steps)
            save_npz(path, context=np.array(context), **data)
        size = min(6, len(rgb) - start)
        expected = {'source_state': (size, len(src)), 'frozen_source': (size, len(src)),
                    'DNa02': (size, len(dst)), 'local_slope': (size, len(dst)),
                    'history': (steps, size, len(dst))}
        for key, shape in expected.items():
            if data[key].shape != shape or not np.isfinite(data[key]).all():
                raise ValueError(f'Invalid cached {key}: {path}')
        batches.append(data)
        print(f'{directory.name}: {start + size}/{len(rgb)} full-network cases', flush=True)
    return {key: np.concatenate([d[key] for d in batches], axis=1 if key == 'history' else 0)
            for key in ('source_state', 'frozen_source', 'DNa02', 'local_slope', 'history')}


def local_jacobian(data, original, rows, cols, scale):
    sign = np.array([1., -1.])
    return (data['frozen_source'][:, cols].astype(float) * original *
            data['local_slope'][:, rows] * sign[rows] / scale)


def metrics(turn, cases, tolerance=.02):
    result = {}
    target = np.array([0 if c['angle'] is None else c['angle'] / 60 for c in cases])
    for split in sorted({c['split'] for c in cases}):
        m = np.array([c['split'] == split for c in cases])
        side = m & (target != 0)
        center = m & (target == 0)
        failures = np.flatnonzero(m & (abs(turn - target) > tolerance))
        result[split] = dict(rmse_turn=float(np.sqrt(np.mean((turn[m] - target[m]) ** 2))),
            direction_correct=int(np.sum(turn[side] * target[side] > 0)), side_total=int(side.sum()),
            blank_center_max_abs_turn=float(np.max(abs(turn[center]))) if center.any() else None,
            within_tolerance=int(np.sum(m & (abs(turn - target) <= tolerance))), total=int(m.sum()),
            failed_indices=failures.tolist(),
            mirror_pair_sum_max=float(max([abs(turn[i] + turn[j]) for i, j in pair_indices(cases)
                                           if m[i]], default=0)))
    return result


def run(args):
    from probe_visual_target import ColourConnectome, GradedT4T5Runtime, EXPERIMENTS, RECORDED_BACKGROUND
    from probe_static_position import groups
    scale_file = EXPERIMENTS / 'r20_turn_benchmark.json'
    scale = float(json.loads(scale_file.read_text(encoding='utf-8'))['calibrated_turn_scale'])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid original R20 calibrated_turn_scale')
    net = ColourConnectome()
    rt = GradedT4T5Runtime(net)
    ids = groups(net, rt)
    dst = ids['DNa02']
    src = np.unique(np.r_[ids['central'], ids['VP']])
    if len(dst) != 2:
        raise ValueError('Expected exactly two DNa02 neurons')
    w = net.W[dst][:, src].tocoo()
    original, rows, cols = w.data.copy(), w.row.copy(), w.col.copy()
    if not len(original):
        raise ValueError('No existing central/VP -> DNa02 edges')
    cases = case_specs()
    rgb, mask = project(net, cases)
    config = dict(version=1, method=METHOD, steps=args.steps, batch=6, rounds=args.rounds,
        bounds=[LOW, HIGH], center_weight=args.center_weight, pair_weight=args.pair_weight,
        ridge=args.ridge, turn_scale=scale, target='angle/60, None and center -> 0',
        readout='clip((DNa02_left-DNa02_right)/original_R20_scale,-1,1)',
        cases=cases, script_sha256=sha(Path(__file__)),
        scale_file_sha256=sha(scale_file), background_sha256=sha(RECORDED_BACKGROUND),
        graph_weight_sha256=array_sha(net.W.indptr, net.W.indices, net.W.data),
        projected_input_sha256=array_sha(rgb, mask),
        central_ids=ids['central'].tolist(), VP_ids=ids['VP'].tolist(),
        dependency_sha256={str(p.relative_to(Path(__file__).resolve().parents[1])): sha(p)
            for p in (Path(__file__).with_name('probe_static_position.py'),
                      Path(__file__).with_name('probe_visual_target.py'),
                      EXPERIMENTS / 'hybrid_runtime.py', EXPERIMENTS / 'r18_acceptance.py')})
    config_path = args.output / 'config.json'
    if args.resume:
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Resume configuration/source/graph hash mismatch')
    else:
        save_json(config_path, config)
    edge_path = args.output / 'initial_edges.npz'
    initial = dict(original=original, source=src[cols], target=dst[rows], gain=np.ones(len(original)))
    if edge_path.exists():
        saved = load_npz(edge_path)
        for key, value in initial.items():
            np.testing.assert_array_equal(saved[key], value)
    else:
        save_npz(edge_path, **initial)
    gain = initial['gain']
    data = collect(args.output / 'replay_00', net, rt, dst, src, original, rows, cols,
                   gain, rgb, mask, args.steps)
    raw = (data['DNa02'][:, 0].astype(float) - data['DNa02'][:, 1]) / scale
    summaries = [dict(round=0, metrics=metrics(np.clip(raw, -1, 1), cases))]
    save_json(args.output / 'progress.json', dict(status='RUNNING', rounds=summaries))
    for round_id in range(1, args.rounds + 1):
        jac = local_jacobian(data, original, rows, cols, scale)
        checkpoint = args.output / f'round_{round_id:02d}_edges.npz'
        fit_path = args.output / f'round_{round_id:02d}_fit.json'
        if checkpoint.exists():
            saved = load_npz(checkpoint)
            if str(saved['parent_gain_sha256']) != array_sha(gain):
                raise ValueError('Checkpoint parent gain mismatch')
            for key in ('original', 'source', 'target'):
                np.testing.assert_array_equal(saved[key], initial[key])
            gain = saved['gain']
            if gain.shape != original.shape or not np.isfinite(gain).all() or np.any((gain < LOW) | (gain > HIGH)):
                raise ValueError('Invalid cumulative checkpoint gains')
            info = json.loads(str(saved['fit_json']))
        else:
            parent = array_sha(gain)
            gain, info = fit_increment(jac, raw, gain, cases, args.center_weight, args.pair_weight, args.ridge)
            save_npz(checkpoint, original=original, source=src[cols], target=dst[rows], gain=gain,
                     parent_gain_sha256=np.array(parent), fit_json=np.array(json.dumps(info)))
        save_json(fit_path, info)
        print(f'Round {round_id}: fit objective={info["objective"]:.6g}; '
              f'proxy unreachable train={len(info["proxy_unreachable_train_indices"])}; '
              f'checkpoint SHA256={sha(checkpoint)}', flush=True)
        data = collect(args.output / f'replay_{round_id:02d}', net, rt, dst, src, original, rows, cols,
                       gain, rgb, mask, args.steps)
        raw = (data['DNa02'][:, 0].astype(float) - data['DNa02'][:, 1]) / scale
        actual = np.clip(raw, -1, 1)
        history_turn = np.clip((data['history'][:, :, 0].astype(float) - data['history'][:, :, 1]) / scale, -1, 1)
        targets = np.array([0 if c['angle'] is None else c['angle'] / 60 for c in cases])
        temporal = dict(sampled_step_metrics={str(t): metrics(history_turn[t-1], cases)
                            for t in sorted({min(8, args.steps), min(12, args.steps), args.steps})},
                        reverse_transient_steps_per_case=np.sum(history_turn * targets[None, :] < 0, axis=0).tolist(),
                        peak_abs_turn_per_case=np.max(abs(history_turn), axis=0).tolist(),
                        full_turn_history=history_turn.tolist())
        summary = dict(round=round_id, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha(checkpoint),
            temporal=temporal,
            metrics=metrics(actual, cases), actual_turn=actual.tolist(), before_clip=raw.tolist(),
            proxy_actual_rmse=float(np.sqrt(np.mean((raw - info['proxy_turn']) ** 2))),
            optimizer_success=info['optimizer_success'],
            proxy_unreachable_train_indices=info['proxy_unreachable_train_indices'])
        summaries.append(summary)
        save_json(args.output / f'round_{round_id:02d}_verification.json', summary)
        save_json(args.output / 'progress.json', dict(status='RUNNING', rounds=summaries))
        print(f'Round {round_id}: verified {summary["metrics"]}', flush=True)
    met = all(v['within_tolerance'] == v['total'] for v in summaries[-1]['metrics'].values())
    report = dict(status='COMPLETE', target_status='MET_OFFLINE_TOLERANCE' if met else 'NOT_MET',
        tolerance_turn=.02, rounds=summaries, method=METHOD, steps=args.steps, batch=6,
        calibrated_turn_scale=scale, config_sha256=sha(config_path),
        limitations=['Static neural readout, not R20 adaptive reference-subtracted command; held input cancels there.',
                     'No game actions executed; executable-scale offline turn is not verified gameplay.',
                     'Only existing central/VP -> DNa02 edges trained; all other weights frozen.',
                     'Local last-substep proxy ignores upstream, temporal and recurrent gradient paths.',
                     'Proxy box infeasibility is not proof of full recurrent network infeasibility.',
                     'Room is a previously explored recorded scene; mirror holdout is not an independent room.'])
    save_json(args.output / 'report.json', report)
    save_json(args.output / 'progress.json', dict(status='COMPLETE', target_status=report['target_status'], rounds=summaries))
    print(f'COMPLETE: {report["target_status"]}; no gameplay success claimed', flush=True)


def self_test():
    cases = case_specs()
    assert len(cases) == 62 and sum(c['split'] == 'train' for c in cases) == 36
    assert len(pair_indices(cases)) == 27
    small = [dict(background='flat', angle=a, split='train') for a in (None, 0, -5, 5)]
    jac = np.array([[.02, -.02], [.01, -.01], [-.1, 0], [0, .1]])
    base = np.zeros(4)
    gain = np.ones(2)
    fitted, info = fit_increment(jac, base, gain, small)
    assert np.linalg.norm(np.array(info['proxy_turn']) - info['target_turn']) < .001
    fitted2, _ = fit_increment(jac, jac @ (fitted - gain), fitted, small)
    assert np.all((fitted2 >= LOW) & (fitted2 <= HIGH))
    _, impossible = fit_increment(np.zeros_like(jac), base, gain, small)
    assert impossible['proxy_unreachable_train_indices'] == [2, 3]
    # 验证局部 Jacobian 对冻结状态单次 tanh 更新的有限差分，不声称全网梯度正确。
    original = np.array([.13, -.21])
    rows, cols = np.array([0, 1]), np.array([0, 1])
    x, z, alpha, scale = np.array([[.4, -.2]]), np.array([[.2, -.3]]), .17, .0004897912418755368
    d = dict(frozen_source=x, local_slope=alpha * (1 - np.tanh(z) ** 2))
    local = local_jacobian(d, original, rows, cols, scale)[0]
    def frozen_update(g):
        q = alpha * np.tanh(z + x * original * (g - 1))
        return (q[0, 0] - q[0, 1]) / scale
    for i in range(2):
        step = np.eye(2)[i] * 1e-5
        numerical = (frozen_update(np.ones(2) + step) - frozen_update(np.ones(2) - step)) / 2e-5
        np.testing.assert_allclose(local[i], numerical, rtol=1e-7)
    with tempfile.TemporaryDirectory(prefix='r24-selftest-') as folder:
        path = Path(folder) / 'edges.npz'
        save_npz(path, original=original, source=cols, target=rows, gain=fitted)
        np.testing.assert_array_equal(load_npz(path)['gain'], fitted)
        with path.open('ab') as handle:
            handle.write(b'corruption')
        try:
            load_npz(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Checkpoint corruption was not rejected')
    print('SELF_TEST_PASS: 62 cases, train/holdout split, mirror pairs, cumulative bounds, '
          'infeasibility, local finite differences, checkpoint roundtrip and hash rejection', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path)
    parser.add_argument('--steps', type=int, default=20, help='完整网络每场景步数，默认20；可设40')
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--center-weight', type=float, default=12.)
    parser.add_argument('--pair-weight', type=float, default=4.)
    parser.add_argument('--ridge', type=float, default=1e-8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.output is None:
        parser.error('训练必须指定独立输出目录')
    if args.steps < 1 or args.rounds < 2:
        parser.error('steps >= 1 且 rounds >= 2（至少两次拟合与完整循环网复验）')
    if any(not np.isfinite(v) or v <= 0 for v in (args.center_weight, args.pair_weight, args.ridge)):
        parser.error('loss 权重和 ridge 必须为有限正数')
    if args.resume:
        if not (args.output / 'config.json').is_file():
            parser.error('续跑目录缺少 config.json')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        save_json(args.output / 'failure.json', dict(status='FAILED', error=str(exc)))
        raise


if __name__ == '__main__':
    main()
