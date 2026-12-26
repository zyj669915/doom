"""Render side-by-side: game frame vs the fly's retinal input (two front ends)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
import arena
from retina import project_pooled

FOV = 120.0


def mosaic(rgb, mask, dirs, size=(760, 300), fov_deg=FOV, yaw=0.0):
    az = (np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0])) - yaw + 180) % 360 - 180
    el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    w, h = size
    img = np.full((h, w, 3), 16, np.uint8)
    inside = mask & (np.abs(az) <= fov_deg / 2) & (np.abs(el) <= 40)
    xs = ((az + fov_deg / 2) / fov_deg * (w - 1)).astype(int)[inside]
    ys = ((40 - el) / 80 * (h - 1)).astype(int)[inside]
    col = (np.clip(rgb[inside], 0, 1) * 255).astype(np.uint8)
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            img[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] = col
    return Image.fromarray(img)


def main(out, pick='MAP01', index=0):
    dirs = np.load(ROOT / 'runs' / 'r35-retina-directions.npy') if (ROOT / 'runs' / 'r35-retina-directions.npy').exists() else None
    sys.path.insert(0, str(ROOT / 'scripts'))
    from brain_tracking import Brain
    if dirs is None:
        b = Brain(ROOT / 'runs' / 'r34-approach' / 'brain5.npz')
        dirs = b.net.directions
    z = np.load(out / f'{pick}.npz')
    meta = json.loads((out / f'{pick}.json').read_text(encoding='utf-8'))
    idx = [i for i, r in enumerate(meta) if r['monsters'] and r['monsters'][0]['w'] > 10]
    i = idx[index] if idx else next(i for i, r in enumerate(meta) if r['monsters'])
    frame, cam = z['frames'][i], z['cams'][i]
    print('scene', i, meta[i])
    Image.fromarray(frame).resize((640, 480), Image.NEAREST).save(out / 'fig-render.png')
    rgb, mask = arena.project_views(dirs, [(frame, cam)], 0)
    mosaic(rgb, mask, dirs, yaw=float(cam[3])).save(out / 'fig-eye-point.png')
    rgb2, mask2, cnt = project_pooled(dirs, frame, cam, radius=2)
    mosaic(rgb2, mask2, dirs, yaw=float(cam[3])).save(out / 'fig-eye-pooled.png')
    print('columns', int(mask.sum()), 'pooled', int(mask2.sum()))


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--pick', default='MAP01')
    p.add_argument('--index', type=int, default=0)
    a = p.parse_args()
    main(a.out, a.pick, a.index)
