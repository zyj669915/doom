"""输入层：模拟复眼的小眼格点采样。

与旧管线的区别（每条都可验证）：
1. 采样单元是"小眼格点"（按感光细胞空间分布聚类得到，每格 ≥1 个细胞），
   不是逐细胞的双线性点采样；
2. 每个格点先做高斯接受角（默认 2.6°）积分，再做可校准的 Hill 光度转换；
3. 左右眼按细胞数做增益归一，抵消注释覆盖带来的 1:2 偏置；
4. 慢适应（数百毫秒）代替逐帧 AGC。

输出：每个感光细胞一个 [0,1] 响应，以及每细胞增益向量。
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def linear_luma(rgb: np.ndarray) -> np.ndarray:
    p = rgb.astype(np.float32) / 255.0
    p = np.where(p <= 0.04045, p / 12.92, ((p + 0.055) / 1.055) ** 2.4)
    return (p * np.asarray([0.2126, 0.7152, 0.0722], np.float32)).sum(axis=2).astype(np.float32)


def hill(x, k=0.35, n=1.0):
    return (x ** n) / (x ** n + k ** n + 1e-9)


class Retina:
    """输入层。viewport 决定"每只眼看到画面哪一块"：

    - "upstream"：与上游 doomfly/prepare.py 一致——每眼 60% 宽视口、水平重叠 20%、
      右眼横向镜像、纵向翻转（u_L = 0.60·z, u_R = 0.40 + 0.60·(1−z), v = 1−z）
    - "half"：每眼各取半幅（我早先的简化，已弃用，仅保留对照）
    """

    def __init__(self, uv, eye_split=0.5, fov_deg=90.0, mode="lattice", viewport="upstream",
                 target_per_eye=600, grid=(32, 32), blur_sigma_deg=2.6,
                 adapt_tau_frames=8.0, adapt_beta=0.5, hill_k=0.35):
        self.uv = np.asarray(uv, np.float64)
        self.eye_split = float(eye_split)
        self.fov_deg = float(fov_deg)
        self.mode = mode
        self.viewport = viewport
        self.blur_sigma_deg = float(blur_sigma_deg)
        self.adapt_tau = float(adapt_tau_frames)
        self.adapt_beta = float(adapt_beta)
        self.hill_k = float(hill_k)

        self.left = self.uv[:, 0] < self.eye_split
        self.right = ~self.left
        local = np.empty_like(self.uv)
        local[self.left, 0] = self.uv[self.left, 0] / self.eye_split
        local[self.right, 0] = (self.uv[self.right, 0] - self.eye_split) / (1 - self.eye_split)
        local[:, 1] = self.uv[:, 1]
        self.local = local

        if mode == "lattice":
            self.node_uv, self.cell_node = self._build_lattice(grid)
        elif mode == "cluster":
            self.node_uv, self.cell_node = self._build_cluster(target_per_eye)
        elif mode == "grid":
            self.node_uv, self.cell_node = self._build_grid(grid)
        elif mode == "cells":
            self.node_uv, self.cell_node = self.uv.copy(), np.arange(len(self.uv))
        else:
            raise ValueError("未知采样模式")

        n_ref = max(int(self.left.sum()), int(self.right.sum()))
        self.rgain = np.ones(len(self.uv), np.float32)
        self.rgain[self.left] = n_ref / max(int(self.left.sum()), 1)
        self.rgain[self.right] = n_ref / max(int(self.right.sum()), 1)
        self.eye_stats = {"left_cells": int(self.left.sum()), "right_cells": int(self.right.sum()),
                          "gain_left": round(float(self.rgain[self.left][0]), 3) if self.left.any() else 1.0,
                          "gain_right": round(float(self.rgain[self.right][0]), 3) if self.right.any() else 1.0,
                          "nodes": int(len(self.node_uv))}
        self.reset()

    # ---------- 几何 ----------
    def _local_to_uv(self, loc, is_left):
        out = np.empty_like(loc)
        if self.viewport == "upstream":
            # 与上游 prepare.py 同一套视口：60% 宽、重叠 20%、右眼镜像、纵向翻转
            if is_left:
                out[:, 0] = 0.60 * loc[:, 0]
            else:
                out[:, 0] = 0.40 + 0.60 * (1.0 - loc[:, 0])
            out[:, 1] = 1.0 - loc[:, 1]
            return out
        if is_left:
            out[:, 0] = loc[:, 0] * self.eye_split
        else:
            out[:, 0] = self.eye_split + loc[:, 0] * (1 - self.eye_split)
        out[:, 1] = loc[:, 1]
        return out

    def _cluster_once(self, pts, d):
        d2 = d * d
        centers = []
        labels = np.empty(len(pts), np.int64)
        for i, p in enumerate(pts):
            if centers:
                arr = np.asarray(centers)
                dist = ((arr - p) ** 2).sum(1)
                j = int(np.argmin(dist))
                if dist[j] < d2:
                    labels[i] = j
                    continue
            centers.append(p)
            labels[i] = len(centers) - 1
        return np.asarray(centers), labels

    def _cluster_with_target(self, pts, target):
        """二分半径，使每只眼的格点数接近 target（两眼采样分辨率相等）。"""
        lo, hi = 1e-4, 0.2
        best = None
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            centers, labels = self._cluster_once(pts, mid)
            n = len(centers)
            if best is None or abs(n - target) < abs(len(best[1]) - target):
                best = (centers, labels)
            if n > target:
                lo = mid
            else:
                hi = mid
        return best

    def _build_lattice(self, grid):
        """人工视网膜栅格：每眼 gw×gh 个采样点，铺满视野，电机只负责搬运。

        为什么不用真实细胞坐标当栅格：confirm 过 3,335 个 R1–R6 只有 825 个互不相同的
        `uv`，密度图上有整排空洞（那是"modal column"估计，不是复眼角点）。
        参考实现（doomfly / FlyDoom）的做法是"把帧下采样成视网膜阵列再铺给感光细胞"，
        这里与之对齐：栅格是建模假设，写进文档；细胞位置只决定它读哪个栅格点。
        """
        gw, gh = grid
        node_uv, cell_node = [], np.zeros(len(self.uv), np.int64)
        n_left_nodes = 0
        for is_left, mask in ((True, self.left), (False, self.right)):
            cu = (np.arange(gw) + 0.5) / gw
            cv = (np.arange(gh) + 0.5) / gh
            gu, gv = np.meshgrid(cu, cv)
            centers = np.stack([gu.ravel(), gv.ravel()], axis=1)
            loc = self.local[mask]
            # 每个感光细胞读离它最近的栅格点
            labels = np.argmin(((loc[:, None, :] - centers[None, :, :]) ** 2).sum(-1), axis=1)
            cell_node[mask] = labels + n_left_nodes
            if is_left:
                n_left_nodes = len(centers)
            node_uv.append(self._local_to_uv(centers, is_left))
        self.grid = (gw, gh)
        self.n_left_nodes = n_left_nodes
        return np.concatenate(node_uv, axis=0), cell_node

    def _build_cluster(self, target_per_eye):
        """两眼用同一聚类半径：保证"每格对应的视角面积"一致，节点数随细胞密度分布。

        细胞数在两眼是 1:2（注释覆盖偏差），若按"每眼相同格点数"聚类，左眼会被迫
        用更粗的角分辨率采样，反而引入不对称；这里改为共享半径，密度差异由 rgain 抵消。
        """
        target_total = 2 * int(target_per_eye)
        lo, hi = 1e-4, 0.2
        best_d, best_n = lo, None
        for _ in range(10):
            mid = 0.5 * (lo + hi)
            n = sum(len(self._cluster_once(self.local[m], mid)[0])
                    for m in (self.left, self.right))
            if best_n is None or abs(n - target_total) < abs(best_n - target_total):
                best_d, best_n = mid, n
            if n > target_total:
                lo = mid
            else:
                hi = mid

        node_uv = []
        cell_node = np.zeros(len(self.uv), np.int64)
        n_left_nodes = 0
        counts = {}
        for is_left, mask in ((True, self.left), (False, self.right)):
            centers, labels = self._cluster_once(self.local[mask], best_d)
            cell_node[mask] = labels + n_left_nodes
            counts["left" if is_left else "right"] = len(centers)
            if is_left:
                n_left_nodes = len(centers)
            node_uv.append(self._local_to_uv(centers, is_left))
        self.cluster_radius = best_d
        self.cluster_nodes = counts
        return np.concatenate(node_uv, axis=0), cell_node

    def _build_grid(self, grid):
        gh, gw = grid
        node_uv, cell_node = [], np.zeros(len(self.uv), np.int64)
        n_left_nodes = 0
        for is_left, mask in ((True, self.left), (False, self.right)):
            loc = self.local[mask]
            cx = (np.arange(gw) + 0.5) / gw
            cy = (np.arange(gh) + 0.5) / gh
            gx, gy = np.meshgrid(cx, cy)
            centers = np.stack([gx.ravel(), gy.ravel()], axis=1)
            dist = ((loc[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            labels = np.argmin(dist, axis=1)
            cell_node[mask] = labels + n_left_nodes
            if is_left:
                n_left_nodes = len(centers)
            node_uv.append(self._local_to_uv(centers, is_left))
        return np.concatenate(node_uv, axis=0), cell_node

    # ---------- 采样 ----------
    def _blurred(self, rgb):
        luma = linear_luma(rgb)
        sigma = self.blur_sigma_deg / (self.fov_deg / rgb.shape[1])
        return gaussian_filter(luma, sigma=sigma, mode="nearest")

    @staticmethod
    def _sample(img, uv):
        h, w = img.shape
        x = np.clip(uv[:, 0] * (w - 1), 0, w - 1)
        y = np.clip(uv[:, 1] * (h - 1), 0, h - 1)
        x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
        x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
        dx = x - x0; dy = y - y0
        return ((1 - dx) * (1 - dy) * img[y0, x0] + dx * (1 - dy) * img[y0, x1]
                + (1 - dx) * dy * img[y1, x0] + dx * dy * img[y1, x1]).astype(np.float32)

    def reset(self):
        self.adapt = np.zeros(len(self.uv), np.float32)
        self.last_node = np.zeros(len(self.node_uv), np.float32)

    def step(self, rgb, adapt=None):
        use_adapt = (self.adapt_beta > 0) if adapt is None else bool(adapt)
        node_val = self._sample(self._blurred(np.asarray(rgb)), self.node_uv)
        self.last_node = node_val
        lum = node_val[self.cell_node]
        if use_adapt:
            a = 1.0 / max(self.adapt_tau, 1.0)
            self.adapt += a * (lum - self.adapt)
            rel = lum / (lum + self.adapt_beta * self.adapt + 1e-4)
        else:
            rel = lum
        return np.clip(hill(rel, k=self.hill_k), 0.0, 1.0).astype(np.float32)

    def __call__(self, rgb):
        return self.step(rgb)
