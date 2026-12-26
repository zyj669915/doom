"""时序测定的独立评估：读权重与逐帧复眼投影，只算 y，再单独评分。

与训练进程分开跑，避免"训练时自评"污染验收。四个模式共用同一批窗口与同一复眼模型。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r40_seq_train import Temporal, Frames, build_batch  # noqa: E402
from r40_train import metrics  # noqa: E402

GATES = dict(direction=.95, effective=.90, empty_turn=.05, center_turn=.05)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--mode', required=True, choices=['static4', 'seq4', 'seq8', 'shuf4'])
    p.add_argument('--weights', type=Path, default=Path('runs/r37/full4/adaptive/calibrated.npz'))
    p.add_argument('--edges', type=Path, default=Path('runs/r40/edges/edges=to-dna02.npz'))
    p.add_argument('--seq', type=Path, default=Path('runs/r41/panel'))
    p.add_argument('--split', default='dev')
    p.add_argument('--block', type=int, default=32)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    doc = json.loads((a.seq / 'seq.json').read_text(encoding='utf-8'))
    seq = dict(np.load(a.seq / f'{a.split}.npz'))
    fr = Frames(a.seq, doc, a.mode)
    model = Temporal(a.weights, a.edges)
    ys = []
    for i in range(0, len(seq['start']), a.block):
        ids = np.arange(i, min(i + a.block, len(seq['start'])))
        rgb = build_batch(fr, seq, ids, 104729)
        ys.append(model.forward_frames(rgb, fr.visible(rgb.shape[1]), jac=False)[0])
    y = np.concatenate(ys)
    m = metrics(y, seq)
    score = dict(mode=a.mode, weights=str(a.weights), split=a.split, n=m['n'],
                 direction=m['direction']['hit'] / max(1, m['direction']['n']),
                 effective=m['effective']['hit'] / max(1, m['effective']['n']),
                 empty_turn=m['empty_turn']['hit'] / max(1, m['empty_turn']['n']),
                 center_turn=(m['center_turn']['hit'] / m['center_turn']['n']) if m['center_turn'] else None,
                 macro=m['macro'], corr=m.get('corr'), detail=m,
                 gates=GATES,
                 passed=dict(direction=bool(m['direction']['hit'] / max(1, m['direction']['n']) >= GATES['direction']),
                             effective=bool(m['effective']['hit'] / max(1, m['effective']['n']) >= GATES['effective']),
                             empty_turn=bool((m['empty_turn']['hit'] / max(1, m['empty_turn']['n'])) <= GATES['empty_turn']),
                             center_turn=None if not m['center_turn'] else bool(
                                 m['center_turn']['hit'] / m['center_turn']['n'] <= GATES['center_turn'])))
    score['adequate'] = all(len(set(seq['stem'][seq['cls']==c]))>=60 for c in ('left','right','center','empty')) and len(set(seq['map'][np.isin(seq['cls'],['left','right'])]))>=3
    score['passed_development']=bool(score['adequate'] and all(score['passed'].values()))
    np.savez(a.out / 'y.npz', y=y, cls=seq['cls'], bearing=seq['bearing'], short=seq['short'])
    (a.out / 'score.json').write_text(json.dumps(score, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: score[k] for k in ('mode', 'n', 'direction', 'effective', 'empty_turn', 'center_turn', 'macro', 'passed')},
                     ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
