"""R40 输入缓存：原版 RGB -> 固定复眼投影（radius=4）-> 分级片层代理。

代理只依赖画面与固定几何，不含任何权重或标签，可被所有实验组复用。
每条记录保留离线标签（动作 0=右 1=停 2=左）与偏角，供训练反馈与独立评分使用；
推理端只读取 rgb/mask。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r37_brain import setup, visual  # noqa: E402
from r37_data import ROOT as R37ROOT, sensor, retina  # noqa: E402

RADIUS = 4
ACTION = dict(right=0, empty=1, center=1, left=2)


def sha(frame):
    return hashlib.sha256(np.ascontiguousarray(frame)).hexdigest()


def rgb_rows(rows):
    net, rt, dst, raw = setup()
    dirs = net.directions
    out = np.empty((len(rows), len(dirs), 3), np.float32)
    cache = {}
    M, mask = None, None
    for i, r in enumerate(rows):
        stem = r['stem']
        if r['origin'] == 'r37':
            if stem not in cache:
                cache[stem] = np.load(R37ROOT / 'cache' / (stem + '.npz'))['rgb']
            out[i] = cache[stem][r['index'], [0, 2, 4, 6].index(RADIUS)]
        else:
            if M is None:
                M, mask = sensor(dirs, RADIUS)
            frames = cache.setdefault(stem, np.load(r['source'])['frames'])
            frame = frames[r['index']]
            if sha(frame) != r['hash']:
                raise ValueError(f'RGB 哈希不符 {stem} #{r["index"]}')
            out[i] = retina(M, mask, frame)
    if M is None:
        M, mask = sensor(dirs, RADIUS)
    return out, np.tile(mask, (len(rows), 1)), (net, rt)


def build(split_path, out, only=None):
    doc = json.loads(Path(split_path).read_text(encoding='utf-8'))
    labels = {}
    for split in ('train', 'dev'):
        if only and split != only:
            continue
        rows = []
        for cls in ('left', 'right', 'center', 'empty'):
            for r in doc['records'][split][cls]:
                rows.append(dict(r, cls=cls, action=ACTION[cls]))
        print(split, len(rows), flush=True)
        rgb, mask, (net, rt) = rgb_rows(rows)
        pieces = []
        for i in range(0, len(rows), 40):
            pieces.append(visual(rt, rgb[i:i + 40], mask[i:i + 40]))
            print('  proxy', min(i + 40, len(rows)), '/', len(rows), flush=True)
        np.savez_compressed(out / f'{split}.npz', rgb=rgb, mask=mask,
                            proxy=np.concatenate(pieces, axis=2),
                            action=np.array([r['action'] for r in rows], np.int8),
                            cls=np.array([r['cls'] for r in rows]),
                            bearing=np.array([r['bearing'] for r in rows], np.float32),
                            short=np.array([r['short'] for r in rows], np.float32),
                            map=np.array([r['map'] for r in rows], np.int16),
                            route=np.array([r['route'] for r in rows], np.int16),
                            hash=np.array([r['hash'] for r in rows]))
        labels[split] = dict(n=len(rows), radius=RADIUS,
                             cls={c: int(sum(1 for r in rows if r['cls'] == c)) for c in ('left', 'right', 'center', 'empty')})
    meta = doc['records']
    out.joinpath('labels.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    out.joinpath('cache.json').write_text(json.dumps(dict(radius=RADIUS, splits=labels), ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(labels, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=Path, default=Path('runs/r40/data/split.json'))
    p.add_argument('--out', type=Path, default=Path('runs/r40/data'))
    p.add_argument('--only', choices=['train', 'dev'])
    a = p.parse_args()
    build(a.split, a.out, a.only)
