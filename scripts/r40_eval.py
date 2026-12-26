"""R40 推理导出：只加载四字段神经权重与画面输入，逐帧写出四步读出。

本进程不读标签（不打开 cls/action 数组），评分由 r40_score.py 另进程完成。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_static_fit import init, Batch  # noqa: E402
from r37_brain import setup  # noqa: E402
from static_enemy import SCALE  # noqa: E402

BLOCK = 40


def build(model_path):
    if model_path is None:
        net, rt, dst, raw = setup()
        return net, rt, dst
    net, rt, dst, raw = init(Path(model_path))
    return net, rt, dst


def predict(net, rt, dst, data):
    W = Batch(net.W)
    ys, steps = [], []
    n = len(data['rgb'])
    for start in range(0, n, BLOCK):
        sl = slice(start, min(start + BLOCK, n))
        rgb, mask = data['rgb'][sl], data['mask'][sl]
        proxy = data['proxy'][:, :, sl]
        h = net.state(len(rgb))
        drive = net.drive(rgb, visible=mask)
        turns = []
        for t in range(len(proxy)):
            for _ in range(5):
                h[rt.ridx] = proxy[t]
                h = (1 - net.alpha) * h + net.alpha * np.tanh(W @ h + drive)
            turns.append((h[dst[0]] - h[dst[1]]) * 15 / SCALE)
        act = np.stack(turns)
        ys.append(np.clip(act, -15, 15).sum(0))
        steps.append(act)
        print('eval', min(start + BLOCK, n), '/', n, flush=True)
    return np.concatenate(ys), np.concatenate(steps, axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, help='四字段神经权重；省略表示未校准原图 F0')
    p.add_argument('--data', type=Path, default=Path('runs/r40/data/dev.npz'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = {k: v for k, v in np.load(a.data).items() if k in ('rgb', 'mask', 'proxy')}
    if set(data) != {'rgb', 'mask', 'proxy'}:
        raise ValueError('推理输入只允许 rgb/mask/proxy')
    data['rgb'] = np.clip(data['rgb'], 0, 1)
    net, rt, dst = build(a.model)
    y, steps = predict(net, rt, dst, data)
    np.savez(a.out / 'outputs.npz', y=y, steps=steps, model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest() if a.model else 'raw',
             data_sha256=hashlib.sha256(Path(a.data).read_bytes()).hexdigest(), n=len(y))
    (a.out / 'outputs.json').write_text(json.dumps(dict(n=int(len(y)), model=str(a.model) if a.model else None,
                                                        mean_abs=float(np.abs(y).mean())), indent=1), encoding='utf-8')
    print(json.dumps(dict(n=int(len(y)), mean_abs=float(np.abs(y).mean())), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
