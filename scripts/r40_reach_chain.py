"""R40 逐级可达性：方案列出的三级突触链，各自对读出的影响量级。

对每一级单独把增益调到 +0.03 / ×4，测 y 的变化 RMS，并与画面本身的 y 跨度比。
阈值：ratio >= 0.05 才算这一级能左右读出，否则按方案换下一级。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_visual_target import read_graph, DEFAULT_ROOT  # noqa: E402
from r37_brain import ColourConnectome  # noqa: E402
from r40_edges import locate  # noqa: E402
from r40_train import Model  # noqa: E402
from neural_static_fit import init  # noqa: E402

GROUPS = [('VP', 'KCg-d'), ('KCg-d', 'MBON'), ('MBON', 'KCg-m'),
          ('T4a', 'LLPC1'), ('T5a', 'LLPC1'), ('LLPC1', 'DNa02'), ('PFL3', 'DNa02')]


def main():
    graph, manifest = read_graph(DEFAULT_ROOT)
    types = np.asarray(manifest['strings']['type'])[graph['neuron_type']].astype(str)
    net0 = ColourConnectome()
    W = net0.W
    data = {k: v for k, v in np.load('runs/r40/data/dev.npz').items()}
    data['rgb'] = np.clip(data['rgb'], 0, 1)
    rng = np.random.default_rng(7)
    ids = np.concatenate([rng.choice(np.flatnonzero(data['cls'] == c), 10, replace=False) for c in ('left', 'right', 'empty')])
    model = Model(Path('runs/r37/full4/adaptive/calibrated.npz'), Path('runs/r40/edges/edges.npz'))
    rgb, mask, proxy = data['rgb'][ids], data['mask'][ids], data['proxy'][:, :, ids]
    model.u = np.zeros(model.E, np.float32)
    model.apply()
    y0, _, _ = model.forward(rgb, mask, proxy, jac=False)
    span = float(np.std(y0))
    print(json.dumps(dict(y_span=span, y_max=float(np.abs(y0).max())), ensure_ascii=False), flush=True)
    base_raw = model.net.W.data.copy()
    report = {}
    for src_prefix, dst_prefix in GROUPS:
        src_ids = np.flatnonzero(np.char.startswith(types, src_prefix))
        dst_ids = np.flatnonzero(np.char.startswith(types, dst_prefix))
        pos, tar, src, orig = locate(W, dst_ids, src_ids)
        if len(pos) == 0:
            continue
        cur = base_raw[pos]
        orig_ref = model.raw.data[pos]
        g0 = cur / orig_ref
        for tag, factor in (('u+0.03', np.exp(0.03)), ('gain_x4', 4.0)):
            g = np.clip(g0 * factor, 0.04, 6.0)
            model.net.W.data[pos] = orig_ref * g
            y1, _, _ = model.forward(rgb, mask, proxy, jac=False)
            d = y1 - y0
            report[f'{src_prefix}->{dst_prefix}'] = dict(
                edges=int(len(pos)), neurons=[int(len(src_ids)), int(len(dst_ids))],
                ratio=float(np.sqrt(np.mean(d ** 2)) / (span + 1e-12)),
                mean_abs=float(np.abs(g - g0).mean()))
            print(src_prefix, '->', dst_prefix, tag, json.dumps(report[f'{src_prefix}->{dst_prefix}'], ensure_ascii=False), flush=True)
            model.net.W.data[pos] = base_raw[pos]
        g = np.clip(g0 * 4.0, 0.04, 6.0)
        model.net.W.data[pos] = orig_ref * g
        y1, _, _ = model.forward(rgb, mask, proxy, jac=False)
        report[f'{src_prefix}->{dst_prefix}']['ratio_x4'] = float(np.sqrt(np.mean((y1 - y0) ** 2)) / (span + 1e-12))
        model.net.W.data[pos] = base_raw[pos]
    Path('runs/r40/reach_chain.json').write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
