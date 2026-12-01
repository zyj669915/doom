"""graded 动力学引擎：替换 spiking LIF，用 flyvis/Lappalainen 式 graded 电位
在全连接组上积分，让视觉信号沿真实突触自然传播（不放电、无活跃集、无 refractory）。

公式（每神经元一个电压 V_i）：
    tau_i * dV_i/dt = -V_i + b_i + sum_j w_ij * max(V_j, 0) + x_i(t)
    w_ij = sign_i * contact_count_ij * gain     （sign_i 是突触前神经元的递质符号）
    x_i   = 外部驱动（retina/lamina/sugar 的电流，以及可选注入 stim）

与旧 engine.py（spiking LIF）的关键区别：
  - 旧：只有 active[] 集合里的神经元被积分，未激活的神经元灌电流无效；放电阈值 -45mV；
    视觉层 graded 细胞被当 spiking → 传播在 visual_projection 断裂。
  - 新：所有神经元都积分；突触前释放 ∝ max(V,0)（整流，连续），无放电阈值。
    graded 细胞（lamina/medulla）能正确地把电位传下去，这是传播恢复的根因。

实现：numba @njit 稀疏推进，复用 graph.npz 的 CSR（ptr/post/weight）。
时间推进用半隐式欧拉（对 tau 无条件稳定，避免旧 CPG 试过的显式发散问题）。

诚实边界：tau/b/sign 是近似参数（见 graded_params.py），本引擎验证的是
"graded 动力学能否恢复视觉→运动传播"，不是已标定的生物学模型。
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit


@njit(cache=True)
def _graded_advance(ptr, post, weight, sign, bias, tau,
                    v, drive, steps, dt, v_clip=5.0):
    """半隐式欧拉推进 graded 方程，带防发散电压钳制。

    v[i] 更新为：v + (dt/tau_i) * (-v + b_i + I_i)  (半隐式)
    其中 I_i = drive[i] + sum_j weight[e] * sign[pre] * max(v[pre], 0)

    防发散：flyvis 靠训练时的正则项把活动钳在 a=5 附近（见 Lappalainen Nature
    2024 方法）。这里用工程近似——把电压 clamp 到 [-v_clip, +v_clip]，等价于
    "活动目标 a=v_clip"的硬版本。没有它，全脑兴奋正反馈环会让 v 指数爆炸
    （实测到 7e15）。这是"graded 模型在任意递归图上必须防发散"的诚实实现，
    不是生物学参数。
    """
    n = v.shape[0]
    for _ in range(steps):
        # 累加突触电流：只对 v>0 的突触前（整流释放）遍历出边
        for i in range(n):
            vi = v[i]
            if vi <= 0.0:
                continue
            rel = vi  # max(vi, 0)
            for e in range(ptr[i], ptr[i + 1]):
                j = post[e]
                drive[j] += weight[e] * sign[i] * rel
        # 半隐式欧拉更新 + 电压钳制
        for i in range(n):
            tau_i = tau[i]
            if tau_i < dt:
                tau_i = dt
            a = dt / tau_i
            nv = (v[i] + a * (bias[i] + drive[i])) / (1.0 + a)
            if nv > v_clip:
                nv = v_clip
            elif nv < -v_clip:
                nv = -v_clip
            v[i] = nv
            drive[i] = 0.0
    return v


class GradedBrain:
    """graded 全脑引擎。接口与旧 Brain/StimBrain 对齐（step 返回 counts 等价物）。

    注意：graded 模型没有"放电计数"，所以 `step` 返回的是"整流后电压"当作
    读出信号（readout 层用整流电压代替放电率）。为兼容旧 readout 接口，
    这里额外提供 `rates`（max(V,0)）作为读出。
    """

    def __init__(self, path, bias=None, tau=None, sign=None, dt=1.0, gain=0.275):
        a = np.load(path)
        for k in ("ptr", "post", "weight", "ids", "retina", "uv", "lamina",
                  "sugar", "superclass"):
            setattr(self, k, a[k])
        self.n = len(self.ids)
        self.dt = float(dt)          # ms，graded 用大步长（flyvis 用 1/50 s = 20ms）
        self.gain = float(gain)      # contact_count -> 电压 的单位增益
        # 参数：若未显式给，用中性默认（bias=0, tau=20ms, sign=+1）
        self.bias = np.zeros(self.n, np.float32) if bias is None else np.asarray(bias, np.float32)
        self.tau = np.full(self.n, 20.0, np.float32) if tau is None else np.asarray(tau, np.float32)
        self.sign = np.ones(self.n, np.float32) if sign is None else np.asarray(sign, np.float32)
        # 突触权重：contact_count * gain * pre_sign（pre_sign 在 advance 里乘，这里存原始）
        self.v = np.full(self.n, 0.0, np.float64)
        self.drive = np.zeros(self.n, np.float64)
        self.stim = np.zeros(self.n, np.float64)
        self.luminance = np.zeros(len(self.retina), np.float32)
        self.sim_ms = 0.0
        # 预校验
        if self.ptr.shape != (self.n + 1,):
            raise ValueError("CSR ptr 形状错误")

    def clear_stim(self):
        self.stim.fill(0)

    def add_stim(self, indices, current):
        idx = np.asarray(indices, np.int64)
        self.stim[idx] += np.float64(current)

    def _receptor_drive(self, luminance):
        # 感光驱动：亮度 -> 电压级输入（graded 无 Hill 饱和，直接线性 + 增益）
        return 3.0 * np.clip(luminance, 0.0, 1.0)

    def step(self, response, duration_ms, retina_gain=1.0, retina_gain_vec=None,
             sugar=False, lamina_bias=0.3):
        """推进一步。response 是每个感光细胞的 [0,1] 响应。"""
        steps = int(round(duration_ms / self.dt))
        if steps < 1:
            steps = 1
        # 低通（与旧版一致，慢适应）
        alpha = 1.0 - math.exp(-steps * self.dt / 10.0)
        self.luminance += alpha * (np.clip(response, 0.0, 1.0) - self.luminance)
        # 外部驱动
        self.drive.fill(0)
        self.drive[self.lamina] = lamina_bias
        gain = retina_gain if retina_gain_vec is None else retina_gain_vec
        self.drive[self.retina] = gain * self._receptor_drive(self.luminance)
        if sugar:
            self.drive[self.sugar] = 3.0
        if self.stim.any():
            self.drive += self.stim
        start = time.perf_counter()
        _graded_advance(self.ptr, self.post, self.weight, self.sign, self.bias,
                        self.tau, self.v, self.drive, steps, self.dt)
        elapsed = time.perf_counter() - start
        self.sim_ms += steps * self.dt
        # 读出：整流电压（graded 的"活动"）替代放电计数
        rates = np.maximum(self.v, 0.0).astype(np.float32)
        return rates, elapsed

    def rates(self):
        return np.maximum(self.v, 0.0).astype(np.float32)
