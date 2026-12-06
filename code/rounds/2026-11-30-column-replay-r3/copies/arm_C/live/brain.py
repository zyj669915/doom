"""脑仿真封装：在冻结的 LIF 引擎上增加两件事。

1. 感光驱动直接由输入层给出（0..1 响应 × 增益），不再用 30L/(0.02+L)；
   那个公式在 L>0.2 已饱和到 95%，是旧管线"视觉贡献只有 15–21%"的机制原因之一。
2. 支持按神经元组注入额外电流（刺激表、可控性验证用）。
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

VENDOR = Path(r"D:\fly\doomfly")
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from doom.engine import Brain, advance  # noqa: E402


class StimBrain(Brain):
    def __init__(self, path, dt=0.1):
        super().__init__(path, dt=dt)
        self.stim = np.zeros(self.n, dtype=np.float32)

    def clear_stim(self):
        self.stim.fill(0)

    def add_stim(self, indices, current):
        """在指定神经元上叠加电流（pA 量级，与 lamina_bias 同单位）。"""
        idx = np.asarray(indices, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n):
            raise ValueError("刺激索引越界")
        self.stim[idx] += np.float32(current)

    def step(self, response, duration_ms, retina_gain=30.0, retina_gain_vec=None,
             sugar=False, lamina_bias=12.0):
        if len(response) != len(self.retina) or not np.all(np.isfinite(response)):
            raise ValueError("每个感光细胞都需要一个有限响应")
        steps = int(round(duration_ms / self.dt))
        if steps < 1:
            raise ValueError("时长过短")
        alpha = 1 - math.exp(-steps * self.dt / 10)
        self.luminance += alpha * (np.clip(response, 0.0, 1.0) - self.luminance)
        self.drive.fill(0)
        self.drive[self.lamina] = lamina_bias
        gain = retina_gain if retina_gain_vec is None else retina_gain_vec
        self.drive[self.retina] = gain * self.luminance
        if sugar:
            self.drive[self.sugar] = 30.0
        if self.stim.any():
            self.drive += self.stim
        # Cells outside the active set can remain skipped only at equilibrium.
        pending = np.flatnonzero(
            (self.active_flag == 0)
            & ((self.drive != 0) | (self.v != -52) | (self.g != 0) | (self.refractory != 0))
        )
        start_active = int(self.nactive[0])
        end_active = start_active + len(pending)
        self.active[start_active:end_active] = pending
        self.active_flag[pending] = 1
        self.nactive[0] = end_active
        self.counts.fill(0)
        start = time.perf_counter()
        self.cursor = advance(self.ptr, self.post, self.weight, self.v, self.g, self.refractory,
                              self.drive, self.queue, self.queue_count, self.cursor, steps, self.dt,
                              self.counts, self.active, self.active_flag, self.nactive)
        elapsed = time.perf_counter() - start
        self.total_spikes += int(self.counts.sum())
        self.sim_ms += steps * self.dt
        return self.counts.copy(), elapsed
