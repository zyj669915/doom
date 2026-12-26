"""R40 空间签名诊断：单帧复眼图上，最“突出”的小眼落在哪一侧，与真实偏角比对。

不用线性回归（1771 维 / 126 样本极易过拟合），只看对比度峰值所在的方位角，
判断“在左还是在右”这个信息在复眼分辨率上到底还在不在。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r37_brain import setup  # noqa: E402


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else 'runs/r40/v3'
    z = dict(np.load(f'{folder}/dev.npz'))
    rgb = np.clip(z['rgb'], 0, 1).mean(2)
    mask = z['mask']
    cls, bear = z['cls'], z['bearing']
    net, rt, dst, raw = setup()
    dirs = net.directions
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    out = {}
    rgb3 = np.clip(z['rgb'], 0, 1)
    for name, sel in (('left', cls == 'left'), ('right', cls == 'right'), ('empty', cls == 'empty')):
        L = rgb3[sel]
        m = mask[sel]
        peak_side, strength, color_side, color_strength = [], [], [], []
        for i in range(len(L)):
            v = L[i].mean(1).astype(np.float32)
            good = m[i] & (np.abs(az) < 60) & (np.abs(el) < 35)
            if good.sum() < 20:
                continue
            base = np.median(v[good])
            d = np.where(good, v - base, 0.0)
            k = int(np.argmax(np.abs(d)))
            peak_side.append(np.sign(az[k]))
            strength.append(float(np.abs(d[k])))
            c = L[i].astype(np.float32)
            cbase = np.median(c[good], axis=0)
            cd = np.linalg.norm(c - cbase, axis=1)
            cd = np.where(good, cd, 0.0)
            kc = int(np.argmax(cd))
            color_side.append(np.sign(az[kc]))
            color_strength.append(float(cd[kc]))
        peak_side = np.array(peak_side)
        out[name] = dict(n=int(len(peak_side)),
                         mean_strength=float(np.mean(strength)) if strength else None,
                         color_strength=float(np.mean(color_strength)) if color_strength else None)
        if name in ('left', 'right'):
            want = 1.0 if name == 'left' else -1.0
            out[name]['peak_on_correct_side'] = float(np.mean(peak_side == want))
            out[name]['color_on_correct_side'] = float(np.mean(np.array(color_side) == want))
    # 居中样本：峰在正中 ±6° 的比例
    cen = cls == 'center'
    if cen.any():
        ok = []
        for i in np.flatnonzero(cen):
            v = rgb[i].astype(np.float32)
            good = mask[i] & (np.abs(az) < 60) & (np.abs(el) < 35)
            base = np.median(v[good])
            d = np.where(good, v - base, 0.0)
            k = int(np.argmax(np.abs(d)))
            ok.append(abs(az[k]) <= 6)
        out['center'] = dict(n=int(cen.sum()), peak_within_6deg=float(np.mean(ok)))
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    Path(f'{folder}/peak.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
