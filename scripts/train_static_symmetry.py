"""R23：拟合已有突触的正增益，并在完整循环网络验证静态左右对称。"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from probe_visual_target import (ColourConnectome, GradedT4T5Runtime, contrast_input,
                                 read_json, write_json, digest)
from probe_static_position import stimuli, arena, FOV
from r18_acceptance import NEURAL_SUBSTEPS


def fit(net, data, cases, bounds):
    src = np.r_[data['ids_central'], data['ids_VP']]
    dst = data['ids_DNa02']
    w = net.W[dst][:, src].tocoo()
    x = np.c_[data['central'], data['VP']][:, w.col].astype(float)
    x *= (1 - 2 * w.row) * w.data * 1e6
    base = -data['right_minus_left'].ravel() * 1e6
    target = np.array([0 if c['angle'] is None else c['angle'] / 10 for c in cases])
    train = np.array([c['background'] in ('flat', 'texture') for c in cases])
    # 每一对的反对称目标同时约束方向和幅度；中心、空场目标均为零。
    # 不改读出阈值，代理的单位始终是 1e-6 DNa02 左减右。
    a, b = x[train], (base - target)[train]
    def loss(d):
        e = a @ d + b
        return float(e @ e + .001 * (d @ d)), 2 * (a.T @ e + .001 * d)
    lo, hi = bounds
    result = minimize(loss, np.zeros(w.nnz), jac=True, method='L-BFGS-B',
                      bounds=[(lo - 1, hi - 1)] * w.nnz,
                      options={'maxiter':5000, 'maxcor':30, 'ftol':1e-12, 'gtol':1e-8})
    gain = 1 + result.x
    delta = csr_matrix((w.data * result.x, (w.row, src[w.col])), shape=(2, net.n), dtype=np.float32)
    info = dict(bounds=list(bounds), success=bool(result.success), message=str(result.message),
                iterations=int(result.nit), objective=float(result.fun), edges=int(w.nnz),
                at_lower=int(np.sum(gain < lo + 1e-5)), at_upper=int(np.sum(gain > hi - 1e-5)),
                gain_rms_change=float(np.sqrt(np.mean(result.x ** 2))),
                proxy_prediction=(base + x @ result.x).tolist(), target=target.tolist())
    return delta, info, dict(target=dst[w.row], source=src[w.col], original=w.data, gain=gain)


def validation_frames():
    # 这些角度不出现在代理拟合数据中；房间已在此前探索中使用，非全新背景。
    backgrounds = {c['background']: f for c, f in stimuli() if c['angle'] is None}
    for name, bg in backgrounds.items():
        h, w = bg.shape[:2]
        y, x = np.indices((h, w))
        focal = w / (2 * np.tan(np.deg2rad(FOV / 2)))
        az = np.degrees(np.arctan(((w - 1) / 2 - x) / focal))
        el = np.degrees(np.arctan(((h - 1) / 2 - y) / focal))
        for angle in (None, 0, -12, 12, -22, 22):
            frame = bg.copy()
            if angle is not None:
                frame[(abs(az - angle) <= 5) & (abs(el) <= 5)] = 30
            yield dict(background=name, angle=angle), frame


def replay(net, rt, dst, delta, rgb, mask, steps):
    h = net.state(len(rgb))
    drive = net.drive(rgb, visible=mask)
    lum = contrast_input(rgb, mask)
    g, neutral = np.repeat(rt.grey, len(rgb), axis=1), rt.grey.copy()
    history = []
    for _ in range(steps):
        g = rt._advance(g, lum)
        neutral = rt._advance(neutral, np.full_like(lum[:1], .5))
        proxy = np.clip((np.maximum(g[rt.gidx], 0) - np.maximum(neutral[rt.gidx], 0)) * rt.scale, -1, 1)
        for _ in range(NEURAL_SUBSTEPS):
            h[rt.ridx] = proxy
            z = net.W @ h
            if delta is not None:
                z[dst] += delta @ h
            h = (1 - net.alpha) * h + net.alpha * np.tanh(z + drive)
        history.append(h[dst].T.copy())
    return np.stack(history)


def metrics(score, cases):
    angles = np.array([np.nan if c['angle'] is None else c['angle'] for c in cases])
    side = np.isfinite(angles) & (angles != 0)
    pairs = []
    for bg in sorted({c['background'] for c in cases}):
        for angle in sorted(set(angles[side & np.array([c['background'] == bg for c in cases])])):
            if angle < 0:
                continue
            i = next(i for i,c in enumerate(cases) if c['background'] == bg and c['angle'] == angle)
            j = next(i for i,c in enumerate(cases) if c['background'] == bg and c['angle'] == -angle)
            l, r = float(score[i]), float(score[j])
            pairs.append(dict(background=bg, angle=float(angle), left=l, right=r,
                              both_correct=l > 0 and r < 0,
                              relative_asymmetry=abs(l+r)/max(abs(l)+abs(r), 1e-12)))
    return dict(correct=int(np.sum(score[side]*angles[side] > 0)), total=int(side.sum()),
                blank_center_max_abs=float(np.max(abs(score[~side]))), pairs=pairs)


def run(args):
    root, out = args.root, args.output
    report = read_json(root / 'report.json')
    data = np.load(root / 'states.npz', allow_pickle=False)
    net = ColourConnectome()
    rt = GradedT4T5Runtime(net)
    dst = data['ids_DNa02']
    np.testing.assert_array_equal(dst, np.r_[rt.base.indices['left'], rt.base.indices['right']])
    variants = [('baseline', None)]
    fits = {}
    saved_fit = read_json(out / 'fit.json') if args.resume else None
    if saved_fit is not None:
        if saved_fit['cache_sha256'] != digest(root / 'states.npz'):
            raise ValueError('训练缓存哈希不匹配，不能续跑')
    for name, bounds in [('bounded2', (.5, 2)), ('bounded4', (.1, 4))]:
        if saved_fit is not None:
            info = saved_fit['fits'][name]
            with np.load(out / (name + '_edges.npz'), allow_pickle=False) as saved:
                edges = {k: saved[k] for k in saved.files}
            np.testing.assert_allclose(np.asarray(net.W[edges['target'], edges['source']]).ravel(), edges['original'])
            rows = np.array([int(np.flatnonzero(dst == t)[0]) for t in edges['target']])
            delta = csr_matrix((edges['original'] * (edges['gain'] - 1), (rows, edges['source'])),
                               shape=(2, net.n), dtype=np.float32)
        else:
            delta, info, edges = fit(net, data, report['cases'], bounds)
            np.savez_compressed(out / (name + '_edges.npz'), **edges)
        fits[name] = info
        variants.append((name, delta))
        print(name, info['success'], info['objective'], flush=True)
    write_json(out / 'fit.json', dict(fits=fits, training='flat and texture, all 24 cached cases',
                                    cache_sha256=digest(root / 'states.npz'), steps=report['steps']))
    frames = list(validation_frames())
    # 加入原始训练场景，检验冻结上游代理与全网重放是否一致。
    audit = [(dict(c, audit=True), f) for c,f in stimuli()
             if c['background'] == 'flat' and c['angle'] in (None, 0, -20, 20)]
    frames += audit
    cases = [c for c,_ in frames]
    inputs = [arena.project_views(net.directions, [(f,np.array([0,0,0,0,0,FOV]))], 0) for _,f in frames]
    rgb, mask = map(np.stack, zip(*inputs))
    outputs = []
    for name, delta in variants:
        chunks = []
        for start in range(0, len(rgb), 6):
            checkpoint = out / f'{name}_{start:02d}.npz'
            if args.resume and checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    history = saved['DNa02']
                if history.shape != (report['steps'], len(rgb[start:start+6]), 2) or not np.isfinite(history).all():
                    raise ValueError(f'无效的重放分块：{checkpoint}')
            else:
                history = replay(net, rt, dst, delta, rgb[start:start+6], mask[start:start+6], report['steps'])
                np.savez_compressed(checkpoint, DNa02=history)
            chunks.append(history)
            print(name, start + history.shape[1], '/', len(rgb), flush=True)
        outputs.append(np.concatenate(chunks, axis=1))
    history = np.stack(outputs)
    np.savez_compressed(out / 'replay.npz', DNa02=history)
    for offset, (case, _) in enumerate(audit, start=len(cases)-len(audit)):
        old = next(i for i,c in enumerate(report['cases']) if c['background']==case['background'] and c['angle']==case['angle'])
        np.testing.assert_allclose(history[0,-1,offset], data['DNa02'][old], rtol=1e-4, atol=1e-9)
    score = (history[:,-1,:,0].astype(float) - history[:,-1,:,1]) * 1e6
    nval = len(cases)-len(audit)
    result = dict(status='COMPLETE', unit='1e-6 DNa02 left minus right', steps=report['steps'],
                  cases=cases, variants=[n for n,_ in variants], scores=score.tolist(),
                  metrics={n:metrics(s[:nval],cases[:nval]) for (n,_),s in zip(variants,score)},
                  limitations=['局部代理拟合，不是 BPTT；全网仅复验', '房间背景此前已探索，不是独立新背景',
                               '固定新角度验证；未执行游戏动作；未验证运动能力回归',
                               '读出为静态 DNa02 差，不是会抵消静态输入的 R20 差分读出'])
    write_json(out / 'report.json', result)
    print(result['metrics'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--root', type=Path, default=Path('runs/r21-static/held40'))
    parser.add_argument('--resume', action='store_true', help='读取已有增益和已完成分块，仅继续未完成复验')
    args = parser.parse_args()
    if args.resume:
        if not (args.output / 'fit.json').is_file():
            parser.error('续跑目录必须包含 fit.json')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        write_json(args.output / 'report.json', dict(status='FAILED', error=str(exc)))
        raise
