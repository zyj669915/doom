"""R40 时序数据集：从原版 Freedoom 2 逐帧采集中构建连续窗口。

约束（与方案一致）：
  * 窗口只在同一局内取连续帧，strip 间距固定 6 tic，绝不跨局拼接；
  * 窗口长度 8 帧，任何条件都不使用窗口之外的帧（无未来帧）；
  * 标签取自窗口**最后一帧**（"此刻怪物在哪"），并要求该目标达到最少可见帧数，
    避免中途换目标造成标签歧义。

输出：每局一份复眼投影（uint8，0..255 对应 0..1）、一份 mask，以及窗口索引表。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r37_brain import setup, contrast_input  # noqa: E402
from r37_data import sensor, retina  # noqa: E402
from r40_split import DEV_MAPS, describe, rank  # noqa: E402
from r40_data import ACTION, RADIUS  # noqa: E402

L = 8
GAP = 40           # 同类窗口之间至少隔这么多帧（240 tic），降低重叠但不至于把短局削空
TIER_S1A = dict(short=24, theta=(8, 30))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episode_rows(jp):
    rows = json.loads(Path(jp).read_text(encoding='utf-8-sig'))
    for i, r in enumerate(rows):
        if r['fov'] != 90:
            raise ValueError(f'视野不是 90 度 {jp}')
        rows[i] = dict(r, **describe(r))
    return rows


def project(jp, np_path, out_dir, cache_dir=None, reuse=False):
    if reuse: raise ValueError('unversioned legacy caches cannot verify protocol')
    z = np.load(np_path)
    rows = episode_rows(jp)
    n = z['frames'].shape[0] if 'frames' in z.files else len(rows)
    if n != len(rows):
        raise ValueError(f'{jp} 帧数 {n} 与 json {len(rows)} 不一致')
    if not hasattr(project,'eye'):
        project.eye=sensor(setup()[0].directions,RADIUS)
    M, mask = project.eye
    name = Path(jp).stem
    cached = Path(cache_dir) / f'{name}.npz' if cache_dir else None
    if cached is not None and cached.exists():
        # 旧轮次缓存里已按 4 个半径存了复眼投影，radius=4 对应半径序列的第 3 项
        table = np.load(cached)['rgb']
        if table.shape[:2] != (n, 4):
            raise ValueError(f'{cached} 缓存形状 {table.shape} 与帧数 {n} 不符')
        rgb = np.clip(np.rint(np.clip(table[:, (0,2,4,6).index(RADIUS)], 0, 1) * 255), 0, 255).astype(np.uint8)
        src = 'cache'
    else:
        frames = z['frames']
        rgb = np.empty((len(frames), len(mask), 3), np.uint8)
        for i, f in enumerate(frames):
            v = retina(M, mask, f)
            rgb[i] = np.clip(np.rint(v * 255), 0, 255).astype(np.uint8)
        src = 'reproject'
    np.savez_compressed(out_dir / 'f' / f'{name}.npz', rgb=rgb, mask=mask)
    return dict(name=name, n=n, map=int(rows[0]['map']), route=int(rows[0]['route']),
                rows=rows, rgb_sha=sha(out_dir / 'f' / f'{name}.npz'), rgb_source=src)


def windows(ep, need=5):
    """同局内连续 L 帧窗口；标签由最后一帧给出。

    目标连续性：末帧必须干净（只有这一个怪物），同一 id 在该窗口内至少 need 帧可见且
    短边 >=12 px。允许中途短暂遮挡或出画，但决策帧不能有歧义。
    """
    rows = ep['rows']
    out = []
    if any(b['t']-a['t']!=6 for a,b in zip(rows,rows[1:])): raise ValueError('bad stride')
    for s in range(len(rows) - L + 1):
        win = rows[s:s + L]
        last = win[-1]
        cls = last['cls']
        if cls == 'empty':
            if any(r['cls'] != 'empty' for r in win):
                continue
        elif cls in ('side', 'center'):
            target = last['objects'][0]['id']
            need_c = 3 if cls == 'center' else need
            seen = sum(1 for r in win for o in r['objects']
                       if o['id'] == target and min(o['w'],o['h']) >= 12)
            if seen < need_c or last['short'] < 12:
                continue
        else:
            continue
        bearing = last['bearing']
        short = last['short']
        sub = 'left' if bearing > 0 else ('right' if bearing < 0 else 'center')
        if cls != 'side': sub = cls
        tier = int(cls == 'empty' or (short >= TIER_S1A['short'] and
                                      (cls == 'center' or TIER_S1A['theta'][0] <= abs(bearing) <= TIER_S1A['theta'][1])))
        out.append(dict(ep=ep['name'], start=s, t0=int(win[0]['t']), cls=sub, meta=cls,
                        bearing=float(bearing), short=float(short), action=ACTION[sub],
                        map=ep['map'], route=ep['route'], tier=tier, hash=last['hash']))
    return out


def thin(rows, gap=GAP):
    keep, last = [], {}
    for r in sorted(rows, key=lambda z: (z['ep'], z['cls'], z['start'])):
        key = (r['ep'], r['cls'])
        if key in last and r['start'] - last[key] < gap:
            continue
        last[key] = r['start']
        keep.append(r)
    return keep


def build(dirs, out, train_cap, dev_cap, cache_dir=None, reuse=False):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'f').mkdir(exist_ok=True)
    if (out/'seq.json').exists(): raise FileExistsError(out)
    eps, allw = [], []
    for d in dirs:
        for jp in sorted(Path(d).glob('m??-r*-s*.json')):
            np_path = jp.with_suffix('.npz')
            ep = project(jp, np_path, out, cache_dir, reuse)
            eps.append(dict(name=ep['name'], n=ep['n'], map=ep['map'], route=ep['route']))
            allw.extend(windows(ep))
            print(json.dumps(dict(ep=ep['name'], frames=ep['n'], windows=sum(1 for w in allw if w['ep'] == ep['name'])),
                             ensure_ascii=False), flush=True)
    seen = set()
    uniq = []
    for w in allw:
        k = (w['ep'], w['start'], w['cls'])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(w)
    counts0 = {}
    for split in ('train', 'dev'):
        pool = [w for w in uniq if (w['map'] in DEV_MAPS) == (split == 'dev')]
        counts0[split] = {c: sum(1 for w in pool if w['cls'] == c) for c in ('left', 'right', 'center', 'empty')}
    sets = {}
    for split, cap in (('train', train_cap), ('dev', dev_cap)):
        pool = thin([w for w in uniq if (w['map'] in DEV_MAPS) == (split == 'dev')])
        d = {}
        for c in ('left', 'right', 'center', 'empty'):
            rows = [w for w in pool if w['cls'] == c]
            d[c] = rank([dict(w,stem=w['ep']) for w in rows], 5011 + ('left','right','center','empty').index(c), cap[c], per_group=3)
        sets[split] = d
    tp = set(w['hash'] for v in sets['train'].values() for w in v)
    dp = set(w['hash'] for v in sets['dev'].values() for w in v)
    if tp & dp:
        raise ValueError(f'训练与开发窗口有 {len(tp & dp)} 个同画面重叠')
    names = {e['name']: i for i, e in enumerate(eps)}
    doc = dict(protocol='r41-endpoint', L=L, gap=GAP, radius=RADIUS, dev_maps=sorted(DEV_MAPS), stride_tics=6,
               episodes=eps, counts_raw=counts0,
               counts={s: {c: len(v) for c, v in sets[s].items()} for s in sets},
               maps={s: {c: sorted({w['map'] for w in v}) for c, v in sets[s].items()} for s in sets},
               groups={s: {c: len({w['ep'] for w in v}) for c, v in sets[s].items()} for s in sets},
               tier_s1a={s: {c: int(sum(w['tier'] for w in v)) for c, v in sets[s].items()} for s in sets})
    print(json.dumps({k: doc[k] for k in ('counts_raw', 'counts', 'groups', 'tier_s1a')}, ensure_ascii=False), flush=True)
    for split in sets:
        arr = {c: [dict(stem=names[w['ep']], start=int(w['start']), t0=int(w['t0']), map=int(w['map']),
                        route=int(w['route']), bearing=float(w['bearing']), short=float(w['short']),
                        action=int(w['action']), tier=int(w['tier'])) for w in v]
               for c, v in sets[split].items()}
        flat = [(c, r) for c, v in arr.items() for r in v]
        np.savez_compressed(out / f'{split}.npz',
                            stem=np.array([r['stem'] for _, r in flat], np.int16),
                            start=np.array([r['start'] for _, r in flat], np.int16),
                            cls=np.array([c for c, _ in flat]),
                            action=np.array([r['action'] for _, r in flat], np.int8),
                            bearing=np.array([r['bearing'] for _, r in flat], np.float32),
                            short=np.array([r['short'] for _, r in flat], np.float32),
                            map=np.array([r['map'] for _, r in flat], np.int16),
                            route=np.array([r['route'] for _, r in flat], np.int16),
                            tier=np.array([r['tier'] for _, r in flat], np.int8))
    (out / 'seq.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dirs', default='data/r40/dev,data/r40/train')
    p.add_argument('--out', type=Path, default=Path('runs/r41/seq'))
    p.add_argument('--cache', type=Path, default=Path('runs/r37/cache'))
    p.add_argument('--reuse', action='store_true', help='复用已投影的 f/*.npz')
    a = p.parse_args()
    dirs = [d for d in a.dirs.split(',') if Path(d).exists()]
    build(dirs, a.out, train_cap=dict(left=420, right=420, center=300, empty=400),
          dev_cap=dict(left=180, right=180, center=180, empty=240), cache_dir=a.cache, reuse=a.reuse)


