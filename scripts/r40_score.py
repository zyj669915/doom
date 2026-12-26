"""R40 独立评分：读取推理输出与离线标签，按第一阶段四条门槛计算分子分母。

方向 >=95%：偏侧目标中 sign(θ)*y > 0（零算失败）
有效转向 >=90%：sign(θ)*y >= 0.8
空场误转 <=5%：无怪物时 |y| >= 0.8
居中误转 <=5%：居中时 |y| >= 0.8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

GATES = dict(direction=.95, effective=.90, empty_false=.05, center_false=.05)


def rate(hit, n):
    return None if not n else dict(hit=int(hit), n=int(n), rate=float(hit / n))


def report(y, data):
    lab, bear = data['cls'], data['bearing']
    side = (lab == 'left') | (lab == 'right')
    left = lab == 'left'
    empty = lab == 'empty'
    center = lab == 'center'
    agree = np.sign(y[side]) * np.sign(bear[side]) > 0
    eff = agree & (np.abs(y[side]) >= .8)
    eff_full = np.zeros(len(y), bool)
    eff_full[side] = eff
    out = dict(n=int(len(y)),
               direction=rate(agree.sum(), side.sum()),
               effective=rate(eff.sum(), side.sum()),
               left_effective=rate(eff_full[left & side].sum(), (left & side).sum()),
               right_effective=rate(eff_full[side & ~left].sum(), (side & ~left).sum()),
               empty_false=rate((np.abs(y[empty]) >= .8).sum(), empty.sum()),
               center_false=rate((np.abs(y[center]) >= .8).sum(), center.sum()),
               mean_abs_empty=float(np.abs(y[empty]).mean()) if empty.any() else None,
               mean_abs_center=float(np.abs(y[center]).mean()) if center.any() else None)
    if side.any():
        out['corr'] = float(np.corrcoef(y[side], bear[side])[0, 1])
        out['per_map'] = {str(int(m)): rate(int(agree[(data['map'] == m)[side]].sum()),
                                            int((side & (data['map'] == m)).sum()))
                          for m in sorted(set(data['map'][side].tolist()))}
    gates = {}
    for key, floor in (('direction', .95), ('effective', .90)):
        v = out[key]
        gates[key] = bool(v and v['rate'] >= floor)
    for key in ('empty_false', 'center_false'):
        v = out[key]
        gates[key] = bool(v and v['rate'] <= .05) if v else None
    out['gates'] = gates
    out['samples_enough'] = bool(out['direction'] and out['direction']['n'] >= 120
                                 and out['empty_false'] and out['empty_false']['n'] >= 60
                                 and out['center_false'] and out['center_false']['n'] >= 60)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outputs', type=Path, required=True)
    p.add_argument('--data', type=Path, default=Path('runs/r40/data/dev.npz'))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    y = np.load(a.outputs)['y']
    data = {k: np.load(a.data)[k] for k in ('cls', 'bearing', 'map')}
    if len(y) != len(data['cls']):
        raise ValueError('输出与标签长度不一致')
    doc = report(y, data)
    text = json.dumps(doc, ensure_ascii=False, indent=1)
    print(text, flush=True)
    if a.out:
        a.out.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
