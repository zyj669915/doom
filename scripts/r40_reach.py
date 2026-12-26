"""R40 可达性诊断：KCg-d->MBON 这 1865 条增益到底能不能影响读出 y。

做法：同一批画面，只改这 1865 条增益（不动别处），比较 y 的变化与
伴随法预测的变化；若实测变化远小于画面本身的 y 差异，说明这一级对本窗口
的读出不可达，按方案的回退分支处理。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r40_train import Model  # noqa: E402


def main():
    base = Path('runs/r37/full4/adaptive/calibrated.npz')
    data = {k: v for k, v in np.load('runs/r40/data/dev.npz').items()}
    data['rgb'] = np.clip(data['rgb'], 0, 1)
    model = Model(base, Path('runs/r40/edges/edges.npz'))
    rng = np.random.default_rng(7)
    ids = []
    for c in ('left', 'right', 'empty'):
        pool = np.flatnonzero(data['cls'] == c)
        ids.append(rng.choice(pool, min(10, len(pool)), replace=False))
    ids = np.concatenate(ids)
    rgb, mask, proxy = data['rgb'][ids], data['mask'][ids], data['proxy'][:, :, ids]
    y0, jac, _ = model.forward(rgb, mask, proxy)
    span = float(np.std(y0))
    print(json.dumps(dict(n=int(len(ids)), y_mean=float(y0.mean()), y_span=span,
                          y_min=float(y0.min()), y_max=float(y0.max())), ensure_ascii=False), flush=True)
    out = {}
    for tag, du in (('u+0.03', 0.03), ('u+0.2', 0.2), ('gain_x4', float(np.log(4)))):
        model.u = np.full(model.E, du, np.float32)
        model.u = np.clip(model.u, np.log(0.04 / model.g0), np.log(6.0 / model.g0))
        model.apply()
        y1, _, _ = model.forward(rgb, mask, proxy, jac=False)
        delta = y1 - y0
        pred = jac.T @ ((model.gain() - model.g0).astype(np.float32))
        out[tag] = dict(max_abs=float(np.abs(delta).max()), rms=float(np.sqrt(np.mean(delta ** 2))),
                        ratio_to_span=float(np.sqrt(np.mean(delta ** 2)) / (span + 1e-12)),
                        jac_prediction_rms=float(np.sqrt(np.mean(pred ** 2))),
                        agreement=float(np.corrcoef(delta, pred)[0, 1]) if delta.std() > 1e-9 else None)
        print(tag, json.dumps(out[tag], ensure_ascii=False), flush=True)
    model.u = np.zeros(model.E, np.float32)
    model.apply()
    # 下游一级：MBON->preDN 495 条是否比蘑菇体更接近读出
    print(json.dumps(dict(note='gain 变化只作用于 1865 条；ratio<0.05 视为不可达'), ensure_ascii=False), flush=True)
    Path('runs/r40/reach.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
