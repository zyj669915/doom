"""脑活动图：用注释表里的真实胞体坐标（somaLocation）渲染，按放电率着色。

坐标来源：data-reference/brain-snapshot-v0/annotations.feather 的 `somaLocation`（int64×3，
MCNS 表坐标，单位 nm），211,577 行里有 141,781 个神经元带坐标。
用 bodyId ↔ graph.npz 的 ids 对齐，取 xy 平面做正面投影（这个投影下左右视叶与中央脑、
下方腹神经索的形状与官方渲染一致）。

渲染分两层：
  底层 = 全部胞体点的对数密度（静态结构，不随放电变化）
  上层 = 每个像素的平均放电率（真实 counts），高斯模糊后映射到热力色，叠加到底层
点云密度与放电率都按像素归一，避免"神经元多的区域显得更亮"的假象。
"""
from __future__ import annotations

import numpy as np
import pyarrow.feather as f
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

ANNOT = r"D:\doom\data-reference\brain-snapshot-v0\annotations.feather"
GW, GH = 300, 300


def _lut():
    stops = np.array([[0, 0, 10], [16, 26, 70], [0, 150, 180], [255, 205, 60], [255, 252, 225]], np.float32)
    x = np.linspace(0, 1, 256)
    xs = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(x, xs, stops[:, i]) for i in range(3)], 1).astype(np.uint8)


class BrainMap:
    def __init__(self, ids):
        self.lut = _lut()
        self.ids = np.asarray(ids, np.int64)
        coords = self._load_coords()
        self.n = len(self.ids)
        self.pos = np.full((self.n, 2), np.nan, np.float32)
        hit = 0
        for i, vid in enumerate(self.ids):
            c = coords.get(int(vid))
            if c is not None:
                self.pos[i] = c
                hit += 1
        self.coverage = hit / max(self.n, 1)

        ok = np.isfinite(self.pos[:, 0])
        p = self.pos[ok]
        lo, hi = p.min(0), p.max(0)
        span = np.maximum(hi - lo, 1)
        self.u = (p[:, 0] - lo[0]) / span[0]
        self.v = (p[:, 1] - lo[1]) / span[1]
        self.cell = (np.clip(self.v, 0, 1) * (GH - 1)).astype(np.int32) * GW + \
                    (np.clip(self.u, 0, 1) * (GW - 1)).astype(np.int32)
        self.node_ok = np.flatnonzero(ok)
        self.density = np.maximum(np.bincount(self.cell, minlength=GW * GH), 1).astype(np.float32)
        base = np.log1p(np.bincount(self.cell, minlength=GW * GH)).reshape(GH, GW)
        base = base / max(float(base.max()), 1e-6)
        self.base = gaussian_filter(base, 0.6)

    def _load_coords(self):
        t = f.read_table(ANNOT, columns=["bodyId", "somaLocation"])
        bids = t["bodyId"].to_pylist()
        locs = t["somaLocation"].to_pylist()
        out = {}
        for b, l in zip(bids, locs):
            if l is not None and len(l) == 3:
                out[int(b)] = (float(l[0]), float(l[1]))
        return out

    def render(self, counts, size=(300, 300), gain=1.0):
        c = np.asarray(counts, np.float32)[self.node_ok]
        act = np.bincount(self.cell, weights=c, minlength=GW * GH)
        rate = (act / self.density).reshape(GH, GW)
        rate = gaussian_filter(rate, 2.4)
        p = max(float(np.percentile(rate, 99.5)), 1e-6)
        z = np.clip(rate / p * gain, 0, 1) ** 0.6

        # 底层结构（暗灰）与活动层（热力色）相加，模拟参考实现里"点云+发光"的观感
        bg = np.repeat((self.base * 0.55)[:, :, None], 3, axis=2)
        fg = self.lut[(z * 255).astype(np.uint8)].reshape(GH, GW, 3).astype(np.float32) / 255.0
        glow = (z[:, :, None] ** 1.2)
        rgb = bg * 0.85 + fg * glow * 1.15
        rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        img = Image.fromarray(rgb, "RGB").resize(size, Image.LANCZOS)
        d = ImageDraw.Draw(img)
        d.text((6, 5), f"soma points {self.coverage*100:.1f}% | color = spikes/neuron/tic", fill=(120, 128, 140))
        return img, float(rate.max())
