"""R36: retrain the existing DNa02 steering synapses on stock-map scenes.

Only positive gain changes on edges that already exist. No new edge, no sign flip,
no external detector, no target information at inference. Bearing labels are the
training target only; the evaluation path never sees them.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-07-r17-interface-repair'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-07-fly-brain-live'))

from brake_fit import init, fit, Batch
from aim_grad import adjoint
from static_enemy import SCALE, save_npz, ColourConnectome, StaticTurnRuntime, groups
from r36_eval import load, project_batch, proxies

EDGES = 85000


def targets(meta):
    goal, weight = [], []
    for m in meta:
        if not m['monsters']:
            goal.append(0.)
            weight.append(30.)
            continue
        b = max(m['monsters'], key=lambda d: abs(d['bearing']))['bearing']
        goal.append(float(np.sign(b) * min(max((abs(b) - 2) / 14, 0), 1) * .5))
        weight.append(8. if abs(b) < 2 else .6)
    return np.array(goal, np.float32), np.array(weight, np.float32)


def steady_batch(net, rt, rgb, mask, proxy, iterations):
    drive = net.drive(rgb, visible=mask)
    h = net.state(len(rgb))
    W = Batch(net.W)
    for _ in range(iterations):
        h[rt.ridx] = proxy
        z = np.tanh(W @ h + drive)
        h = (1 - net.alpha) * h + net.alpha * z
    h[rt.ridx] = proxy
    deriv = 1 - (z * z).mean(1)
    return h, deriv


def main(out, model, folders, rounds, limit_frames, iterations):
    out.mkdir(parents=True, exist_ok=False)
    if str(model).lower() == 'none':
        net = ColourConnectome()
        raw = net.W.copy()
        rt = StaticTurnRuntime(net, SCALE)
        dst = groups(net, rt)['DNa02']
    else:
        net, rt, dst, raw = init(Path(model))
    src, tar = raw.indices, np.repeat(np.arange(net.n, dtype=np.int32), np.diff(raw.indptr))
    current = net.W.data / raw.data
    frames, cams, meta = [], [], []
    for folder in folders:
        f, c, m = load(folder)
        frames += f
        cams.append(c)
        meta += m
    cams = np.concatenate(cams)
    choose = np.arange(len(frames))
    if limit_frames and len(choose) > limit_frames:
        rng = np.random.default_rng(3)
        mon = [i for i, m in enumerate(meta) if m['monsters']]
        emp = [i for i, m in enumerate(meta) if not m['monsters']]
        take = list(rng.choice(mon, min(len(mon), int(limit_frames * .8)), replace=False))
        take += list(rng.choice(emp, min(len(emp), limit_frames - len(take)), replace=False))
        choose = np.sort(np.array(take))
    frames = [frames[i] for i in choose]
    cams = cams[choose]
    meta = [meta[i] for i in choose]
    goal, weight = targets(meta)
    (out / 'config.json').write_text(json.dumps(dict(model=str(model), folders=[str(f) for f in folders],
                                                     frames=len(frames), edges=EDGES,
                                                     rounds=rounds, iterations=iterations), indent=1), encoding='utf-8')
    print('frames', len(frames), 'monster', int((weight < 10).sum()), flush=True)

    log = []
    for r in range(rounds + 1):
        t0 = time.time()
        rgb, mask = project_batch(net, frames, cams)
        proxy = proxies(rt, rgb, mask)
        h, deriv = steady_batch(net, rt, rgb, mask, proxy, iterations)
        y = (h[dst[0]] - h[dst[1]]) * 15 / SCALE
        acc = np.mean(np.sign(y[weight < 10]) == np.sign(goal[weight < 10]))
        print(r, 'acc', round(float(acc), 3), 'empty', round(float(np.mean(np.abs(y[weight > 10]))), 3),
              'sec', round(time.time() - t0), flush=True)
        log.append(dict(round=r, acc=float(acc), turns=y.tolist()))
        (out / 'train.json').write_text(json.dumps(log), encoding='utf-8')
        if r == rounds:
            break
        e = adjoint(net, rt, dst, deriv).sum(1)
        v = np.std(h, axis=1)
        importance = np.abs(e[tar] * raw.data) * v[src]
        idx = np.argpartition(-importance, EDGES)[:EDGES]
        jac = h[src[idx]].T * (e[tar[idx]] * raw.data[idx])
        jac = np.ascontiguousarray(jac, dtype=np.float32)
        reg = [.0004, .00012, .00004, .000015][min(r, 3)]
        d = fit(jac, goal - y, weight, current[idx], reg, .18 if r < 2 else .11)
        print('pred', round(float(np.mean(np.abs(y + jac @ d - goal))), 4), 'norm', round(float(np.linalg.norm(d)), 3), flush=True)
        current[idx] += .9 * d
        net.W.data[:] = raw.data * current
        keep = current != 1
        save_npz(out / f'brain{r + 1}.npz', source=src[keep], target=tar[keep],
                 original=raw.data[keep], gain=current[keep])
        del h, jac
    (out / 'done.json').write_text(json.dumps(dict(rounds=rounds, frames=len(frames))), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--model', default=str(ROOT / 'runs' / 'r33-j' / 'regular.npz'))
    p.add_argument('--folders', nargs='+', default=[str(ROOT / 'data' / 'r36' / 'train')])
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--frames', type=int, default=384)
    p.add_argument('--iterations', type=int, default=26)
    a = p.parse_args()
    main(a.out, a.model, [Path(f) for f in a.folders], a.rounds, a.frames, a.iterations)
