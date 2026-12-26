"""R36 evaluation on stock-map scenes. Frozen or trained checkpoint, same input path.

Only rendered frames reach the brain. Monster bearings come from the engine labels
and are used for scoring only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-07-r17-interface-repair'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-07-fly-brain-live'))

from neural_static_fit import init, Batch
from static_enemy import SCALE, contrast_input, NEURAL_SUBSTEPS
import arena

FOV = 120.0


def project_batch(net, frames, cams):
    rgb, mask = map(np.stack, zip(*(arena.project_views(net.directions, [(f, c)], 0)
                                    for f, c in zip(frames, cams))))
    return rgb, mask


def proxies(rt, rgb, mask, passes=8):
    lum = contrast_input(rgb, mask)
    g = np.repeat(rt.grey, len(rgb), axis=1)
    neutral = rt.grey.copy()
    out = None
    for _ in range(passes):
        g = rt._advance(g, lum)
        neutral = rt._advance(neutral, np.full_like(lum[:1], .5))
        out = np.clip((np.maximum(g[rt.gidx], 0) - np.maximum(neutral[rt.gidx], 0)) * rt.scale, -1, 1)
    return out


def load(folder):
    frames, cams, meta = [], [], []
    for p in sorted(Path(folder).glob('*.npz')):
        rows = json.loads((Path(folder) / (p.stem + '.json')).read_text(encoding='utf-8'))
        z = np.load(p)
        for f, c, r in zip(z['frames'], z['cams'], rows):
            frames.append(f)
            cams.append(c)
            meta.append(dict(map=p.stem, monsters=r['monsters']))
    return frames, np.asarray(cams), meta


def evaluate(model, folder, batch=40, iterations=26):
    net, rt, dst, raw = init(Path(model))
    W = Batch(net.W)
    frames, cams, meta = load(folder)
    turns = []
    for start in range(0, len(frames), batch):
        sl = slice(start, start + batch)
        rgb, mask = project_batch(net, frames[sl], cams[sl])
        proxy = proxies(rt, rgb, mask)
        drive = net.drive(rgb, visible=mask)
        h = net.state(len(rgb))
        for _ in range(iterations):
            h[rt.ridx] = proxy
            z = np.tanh(W @ h + drive)
            h = (1 - net.alpha) * h + net.alpha * z
        h[rt.ridx] = proxy
        turns.extend(((h[dst[0]] - h[dst[1]]) * 15 / SCALE).tolist())
        print('eval', min(start + batch, len(frames)), '/', len(frames), flush=True)
    return np.array(turns), meta


def report(turns, meta):
    mon = [i for i, m in enumerate(meta) if m['monsters']]
    emp = [i for i, m in enumerate(meta) if not m['monsters']]
    bearings = np.array([max(meta[i]['monsters'], key=lambda d: abs(d['bearing']))['bearing'] for i in mon])
    t = turns[mon]
    out = dict(scenes=len(meta), monster=len(mon), empty=len(emp),
               mean_abs_empty=float(np.mean(np.abs(turns[emp]))) if emp else None,
               frac_empty_moving=float(np.mean(np.abs(turns[emp]) > .1)) if emp else None)
    for th in (3, 10, 20):
        sel = np.abs(bearings) > th
        if sel.any():
            acc = float(np.mean(np.sign(t[sel]) == np.sign(bearings[sel])))
            base = float(np.mean(bearings[sel] < 0))
            out[f'acc_gt{th}'] = dict(n=int(sel.sum()), acc=acc, const_right=max(base, 1 - base))
    out['corr'] = float(np.corrcoef(bearings, t)[0, 1]) if len(t) > 2 else None
    out['mean_turn'] = float(np.mean(t)) if len(t) else None
    out['mean_abs_turn'] = float(np.mean(np.abs(t))) if len(t) else None
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('folder')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    turns, meta = evaluate(a.model, a.folder)
    res = report(turns, meta)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(model=str(a.model), folder=str(a.folder), metrics=res,
                                         turns=turns.tolist()), indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))
