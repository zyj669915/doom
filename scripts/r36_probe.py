"""用线性探针判断：复眼采样里到底有没有'怪物在哪边'的信息。
不改动脑网、不训练突触，只判断信息上限，用于定位瓶颈在前端还是读出。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-connectome-rnn-r13'))
import retina
import controller


def load(folder):
    xs, ys, ids = [], [], []
    for npz in sorted(Path(folder).glob('MAP*.npz')):
        meta = json.loads(npz.with_suffix('.json').read_text(encoding='utf-8'))
        with np.load(npz) as z:
            frames, cams = z['frames'], z['cams']
        for k, scene in enumerate(meta):
            mon = scene['monsters']
            bearing = max(mon, key=lambda d: abs(d['bearing']))['bearing'] if mon else None
            xs.append((frames[k], cams[k]))
            ys.append(bearing if bearing is not None else np.nan)
            ids.append(npz.stem)
    return xs, np.array(ys, dtype=np.float64), ids


def build(xs, dirs, radius):
    out = np.empty((len(xs), len(dirs)), dtype=np.float32)
    for i, (frame, cam) in enumerate(xs):
        out[i] = retina.project_pooled(dirs, frame, cam, 0.0, radius)[0].mean(1)
    return out


def fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ (y - y.mean()))
    return w, mu, sd, y.mean()


def apply(m, X):
    w, mu, sd, b = m
    return ((X - mu) / sd) @ w + b


def score(pred, y):
    mon = ~np.isnan(y)
    out = {}
    for th in (3, 10, 20):
        sel = mon & (np.abs(y) > th)
        out[f'acc_gt{th}'] = dict(n=int(sel.sum()),
                                  acc=float(np.mean(np.sign(pred[sel]) == np.sign(y[sel]))),
                                  const_right=float(max(np.mean(y[sel] < 0), np.mean(y[sel] > 0))))
    emp = ~mon
    out['empty'] = dict(n=int(emp.sum()), mean_abs=float(np.mean(np.abs(pred[emp]))) if emp.any() else None)
    sel = mon & (np.abs(y) > 3)
    out['corr'] = float(np.corrcoef(pred[sel], y[sel])[0, 1]) if sel.sum() > 2 else None
    return out


def main(a):
    dirs = controller.eye_directions(a.root, a.columns)
    xtr, ytr, _ = load(Path(a.data) / 'train')
    xte, yte, idte = load(Path(a.data) / 'test')
    print('frames', len(xtr), len(xte), 'dirs', dirs.shape, flush=True)
    report = {}
    for radius in (0, 1, 2, 4, 8, 16):
        Ftr, Fte = build(xtr, dirs, radius), build(xte, dirs, radius)
        # 去背景：每帧减去自身均值，等同于只保留对比度
        Ftr = Ftr - Ftr.mean(1, keepdims=True)
        Fte = Fte - Fte.mean(1, keepdims=True)
        mon = ~np.isnan(ytr)
        m = fit(Ftr[mon], ytr[mon], a.lam)
        r = score(apply(m, Fte), yte)
        report[f'r{radius}'] = r
        print('radius', radius, json.dumps(r, ensure_ascii=False), flush=True)
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=r'D:\fly\connectome_raw\remote_r5\diagnostics\2026-12-01-full-vision-r5')
    p.add_argument('--columns', type=int, default=1771)
    p.add_argument('--data', default=r'D:\doom\data\r36')
    p.add_argument('--out', default=r'D:\doom\runs\r36-a\probe.json')
    p.add_argument('--lam', type=float, default=1e4)
    main(p.parse_args())
