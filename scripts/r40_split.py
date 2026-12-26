"""R40 数据划分：按地图固定训练/开发，按原版 metadata 重新分组，不改任何标签规则。

类别定义（全部离线，只进标签缓冲）：
  side     单一可见怪物，短边 >=12 px，|θ|>3°（S1a 为其中 短边>=24 且 8<=|θ|<=30 的子集）
  center   单一可见怪物，短边 >=12 px，|θ|<=2°
  empty    没有可见怪物
  small    短边 <12 px（单列，不进四类主表）
  conflict 对侧存在面积 >= 主目标 1/4 的竞争者（S1c 困难集）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
DEV_MAPS = {4, 11, 17, 18, 19, 20}
R37 = Path('data/r37')
R38 = Path('data/r38/train')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def describe(row):
    objs = row.get('objects') or []
    if not objs:
        return dict(cls='empty', bearing=0.0, short=0, area=0, name='', n=0, competitor=0.0)
    objs = sorted(objs, key=lambda o: -o['area'])
    o = objs[0]
    bearing = math.degrees(math.atan((159.5 - o['cx']) / 160))
    short = min(o['w'], o['h'])
    rival = max([j['area'] for j in objs[1:] if math.atan((159.5 - j['cx']) / 160) * bearing < 0] or [0])
    if len(objs) > 1:
        cls = 'conflict'          # 多怪：S1c 困难集，不进四类主表
    elif short < 12:
        cls = 'small'
    elif rival >= .25 * o['area']:
        cls = 'conflict'
    elif abs(bearing) <= 2:
        cls = 'center'
    elif abs(bearing) > 3:
        cls = 'side'
    else:
        cls = 'band'
    return dict(cls=cls, bearing=bearing, short=short, area=o['area'], name=o['name'], n=len(objs),
                competitor=float(rival / max(1, o['area'])))


def scan(root, tag, pattern='m??-r?.json'):
    rows = []
    for p in sorted(Path(root).glob(pattern)):
        for i, r in enumerate(json.loads(p.read_text(encoding='utf-8-sig'))):
            if r['fov'] != 90:
                raise ValueError('视野不是 90 度')
            rows.append(dict(source=str(p.with_suffix('.npz')), stem=p.stem, index=i, map=int(r['map']),
                             route=int(r['route']), t=int(r['t']), hash=r['hash'], origin=tag, **describe(r)))
    return rows


def pick(rows, spacing=18):
    """同一局同一类内相邻帧几乎重复，按 tick 间隔去重，保留靠前者。

    去重必须在分类之后、且只在本类内进行：先分类再各自去重，否则同一局里
    别的类别（侧向）的帧会把相邻的居中帧挤掉（此前居中样本 15 -> 1 就是这个顺序错）。
    """
    keep, last = [], {}
    for r in sorted(rows, key=lambda z: (z['stem'], z['cls'], z['t'])):
        key = (r['stem'], r['cls'])
        if key in last and r['t'] - last[key] < spacing:
            continue
        last[key] = r['t']
        keep.append(r)
    return keep


def rank(rows, seed, cap, per_group=6):
    """类内先按局均衡，再按地图均衡抽，避免同一条路线刷满。"""
    if len(rows) <= cap:
        return list(rows)
    rng = np.random.default_rng(seed)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r['stem']].append(r)
    for v in by_group.values():
        rng.shuffle(v)
    order, out = sorted(by_group), []
    while len(out) < cap and order:
        alive = []
        for k in order:
            v = by_group[k]
            out.extend(v[:per_group])
            if len(v) > per_group:
                by_group[k] = v[per_group:]
                alive.append(k)
        order = alive
    return out[:cap]


def build(split_out):
    split_out.mkdir(parents=True, exist_ok=False)
    raw = scan(R37, 'r37') + scan(R38, 'r38') + scan(Path('data/r40/dev'), 'r40', 'm??-r*-s*.json') \
        + scan(Path('data/r40/train'), 'r40', 'm??-r*-s*.json')
    print('scanned', len(raw), flush=True)
    seen, uniq = set(), []
    for r in raw:
        if r['hash'] in seen:
            continue
        seen.add(r['hash'])
        r['split'] = 'dev' if r['map'] in DEV_MAPS else 'train'
        uniq.append(r)
    # 训练集只用 S1 需要的四类；small/conflict/band 保留在清单里但不进主训练
    datasets = {}
    for split in ('train', 'dev'):
        pool = pick([r for r in uniq if r['split'] == split])
        left = [r for r in pool if r['cls'] == 'side' and r['bearing'] > 0]
        right = [r for r in pool if r['cls'] == 'side' and r['bearing'] < 0]
        center = [r for r in pool if r['cls'] == 'center']
        empty = [r for r in pool if r['cls'] == 'empty']
        cap_side = 420 if split == 'train' else 120
        n_side = min(cap_side, len(left), len(right))
        left = rank(left, 4011, n_side, 8)
        right = rank(right, 4023, n_side, 8)
        center = rank(center, 4047, 200 if split == 'train' else 120, 4)
        empty = rank(empty, 4079, 640 if split == 'train' else 240, 6)
        datasets[split] = dict(left=left, right=right, center=center, empty=empty)
    hashes = {k: {r['hash'] for v in datasets[k].values() for r in v} for k in datasets}
    if hashes['train'] & hashes['dev']:
        raise ValueError('训练与开发出现重复帧')
    doc = dict(dev_maps=sorted(DEV_MAPS), spacing_tics=18,
               counts={s: {c: len(v) for c, v in datasets[s].items()} for s in datasets},
               groups={s: {c: len({(r['map'], r['route']) for r in v}) for c, v in datasets[s].items()} for s in datasets},
               maps={s: {c: sorted({r['map'] for r in v}) for c, v in datasets[s].items()} for s in datasets},
               names={s: {c: dict(Counter(r['name'] for r in v).most_common(8)) for c, v in datasets[s].items()} for s in datasets},
               gaps=dict(blind='Freedoom 2 的 32 张图均已在本项目中使用过，同版本未见地图为零',
                         dev_center=int(len(datasets['dev']['center'])),
                         note='开发集四类各 60 个不同场景的要求在开发集尚未满足，需补采'),
               records={s: datasets[s] for s in datasets},
               sources=dict(r37=sha(R37 / 'm01-r0.json'), r38=sha(R38 / 'm01-r4.json')))
    (split_out / 'split.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(dict(counts=doc['counts'], groups=doc['groups']), ensure_ascii=False), flush=True)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('runs/r40/data'))
    a = p.parse_args()
    build(a.out)


if __name__ == '__main__':
    main()
