"""时序管线冒烟检验：四组模式的前向、梯度形状、以及"状态确实逐帧延续"的证据。

只用少量窗口，不训练。检查项：
  1) 四种模式都能跑通，y 形状正确；
  2) static4 与 seq4 用同一批窗口但时序不同，y 不应完全相同（说明不是简单换缓存）；
  3) 梯度 piece 形状 (边数, B) 且有限。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r40_seq_train import Temporal, Frames, build_batch  # noqa: E402

SEQ = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/r40/seq_smoke')
EDGES = Path(sys.argv[2] if len(sys.argv) > 2 else 'runs/r40/edges/edges=to-dna02.npz')


def main():
    doc = json.loads((SEQ / 'seq.json').read_text(encoding='utf-8'))
    split = 'train' if (SEQ / 'train.npz').exists() and len(np.load(SEQ / 'train.npz')['start']) else 'dev'
    seq = dict(np.load(SEQ / f'{split}.npz'))
    ids = np.arange(min(3, len(seq['start'])))
    model = Temporal(Path('runs/r37/full4/adaptive/calibrated.npz'), EDGES)
    out = {}
    for mode in ('static4', 'seq4', 'seq8', 'shuf4'):
        fr = Frames(SEQ, doc, mode)
        rgb = build_batch(fr, seq, ids, 11)
        t0 = time.perf_counter()
        y, piece, _ = model.forward_frames(rgb, fr.visible(rgb.shape[1]))
        dt = time.perf_counter() - t0
        out[mode] = dict(y=[round(float(v), 3) for v in y], T=int(rgb.shape[0]),
                         shape=list(piece.shape), finite=bool(np.isfinite(piece).all()),
                         grad_rms=round(float(np.sqrt(np.mean(piece ** 2))), 6), seconds=round(dt, 2))
        print(json.dumps({mode: out[mode]}, ensure_ascii=False), flush=True)
    same = np.allclose([out['static4']['y']], [out['seq4']['y']])
    print(json.dumps(dict(static4_equals_seq4=bool(same),
                          note='若为 false 说明时序确实改变了内部状态'), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
