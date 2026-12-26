"""R40 信息上限：用固定复眼采样做线性探针（不碰脑网），估这一输入下
四类判别的上限。目的是判断阶段一门槛（方向 95%）是训练问题还是输入问题。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(split, folder='runs/r40/data'):
    z = np.load(f'{folder}/{split}.npz')
    rgb = np.clip(z['rgb'], 0, 1).mean(2)          # 亮度
    return rgb, z['cls'], z['bearing'], z['map']


def fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda T: ((T - mu) / sd) @ w + y.mean()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--dir', default='runs/r40/data')
    p.add_argument('--out', default='runs/r40/ceiling.json')
    a = p.parse_args()
    xtr, ctr, btr, _ = load('train', a.dir)
    xte, cte, bte, mte = load('dev', a.dir)
    xtr = xtr - xtr.mean(1, keepdims=True)
    xte = xte - xte.mean(1, keepdims=True)
    out = {}
    side = (ctr == 'left') | (ctr == 'right')
    model = fit(xtr[side], btr[side], 1e3)
    pred = model(xte)
    tside = (cte == 'left') | (cte == 'right')
    agree = np.sign(pred[tside]) * np.sign(bte[tside]) > 0
    out['bearing_sign'] = dict(hit=int(agree.sum()), n=int(tside.sum()), rate=float(agree.mean()))
    emp = cte == 'empty'
    out['empty_false'] = dict(hit=int((np.abs(pred[emp]) >= .8).sum()), n=int(emp.sum()))
    # 有怪 vs 空场（二分类，用岭回归近似）
    lab = (ctr != 'empty').astype(float)
    m2 = fit(xtr, lab, 1e3)
    s = m2(xte)
    thr = 0.5
    out['monster_vs_empty'] = dict(acc=float(((s > thr) == (cte != 'empty')).mean()),
                                   auc_like=float(np.mean(s[cte != 'empty']) - np.mean(s[cte == 'empty'])))
    # 左 vs 右（二分类，仅偏侧样本）
    lab2 = (ctr[side] == 'left').astype(float)
    m3 = fit(xtr[side], lab2, 1e3)
    s3 = m3(xte[tside])
    out['left_vs_right'] = dict(acc=float(((s3 > .5) == (bte[tside] > 0)).mean()),
                                mean_left=float(s3[bte[tside] > 0].mean()),
                                mean_right=float(s3[bte[tside] < 0].mean()))
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
