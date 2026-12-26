"""第二种目标定义下的信息量检查：
目标的选取会影响"正确方向"是否有意义。这里把目标改成画面里最大的那只怪物
（离玩家最近、看得最清），并分层看不同显见尺寸。仍然只是线性探针，不改脑网。"""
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
    xs, bear, size, empty = [], [], [], []
    for npz in sorted(Path(folder).glob('MAP*.npz')):
        meta = json.loads(npz.with_suffix('.json').read_text(encoding='utf-8'))
        with np.load(npz) as z:
            frames, cams = z['frames'], z['cams']
        for k, scene in enumerate(meta):
            mon = scene['monsters']
            xs.append((frames[k], cams[k]))
            if mon:
                m = max(mon, key=lambda d: d['w'] * d['h'])
                bear.append(m['bearing'])
                size.append(min(m['w'], m['h']))
            else:
                bear.append(np.nan)
                size.append(0.0)
            empty.append(not mon)
    return xs, np.array(bear), np.array(size), np.array(empty)


def feats(xs, dirs, radius):
    F = np.empty((len(xs), len(dirs)), np.float32)
    for i, (frame, cam) in enumerate(xs):
        F[i] = retina.project_pooled(dirs, frame, cam, 0.0, radius)[0].mean(1)
    return F - F.mean(1, keepdims=True)


def ridge(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda T: ((T - mu) / sd) @ w + y.mean()


def report(pred, y, size, empty, minsize):
    sel = (~np.isnan(y)) & (size >= minsize) & (np.abs(y) > 3)
    row = dict(n=int(sel.sum()))
    if sel.sum() < 10:
        return row
    row['acc'] = float(np.mean(np.sign(pred[sel]) == np.sign(y[sel])))
    row['const'] = float(max(np.mean(y[sel] < 0), np.mean(y[sel] > 0)))
    row['corr'] = float(np.corrcoef(pred[sel], y[sel])[0, 1])
    return row


def main(a):
    dirs = controller.eye_directions(a.root, a.columns)
    xtr, ytr, str_, _ = load(Path(a.data) / 'train')
    xte, yte, ste, emp = load(Path(a.data) / 'test')
    out = {}
    for radius in (0, 2, 6):
        Ftr, Fte = feats(xtr, dirs, radius), feats(xte, dirs, radius)
        sel = ~np.isnan(ytr)
        model = ridge(Ftr[sel], ytr[sel], a.lam)
        pred = model(Fte)
        for m in (0, 8, 16, 24, 32):
            out[f'r{radius}_min{m}'] = report(pred, yte, ste, emp, m)
        print(radius, json.dumps(out[f'r{radius}_min0'], ensure_ascii=False), flush=True)
    for k in sorted(out):
        print(k, json.dumps(out[k], ensure_ascii=False), flush=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default=r'D:\fly\connectome_raw\remote_r5\diagnostics\2026-12-01-full-vision-r5')
    p.add_argument('--columns', type=int, default=1771)
    p.add_argument('--data', default=r'D:\doom\data\r36')
    p.add_argument('--out', default=r'D:\doom\runs\r36-a\probe2.json')
    p.add_argument('--lam', type=float, default=1e4)
    main(p.parse_args())
