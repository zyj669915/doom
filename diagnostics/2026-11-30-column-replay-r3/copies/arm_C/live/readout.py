"""输出层：从脑活动到动作，以及刺激用的解剖分组。

本文件不含任何老师/学生/蒸馏逻辑。读出映射是"工程化的摇杆标定"，
不是生理学意义上的运动语义——这一点必须如实写在报告里。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# 读出候选：下行神经元 + 运动神经元（详见 readout_pool）
READOUT_SUPERCLASSES = ("descending_neuron", "vnc_motor", "cb_motor")

# 刺激表使用的解剖分组（超类级）
STIM_GROUPS = ("ol_sensory", "ol_intrinsic", "visual_projection", "cb_intrinsic",
               "descending_neuron", "vnc_intrinsic", "vnc_motor", "cb_motor",
               "ascending_neuron", "visual_centrifugal")


def load_manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Readout:
    """固定读出：把指定细胞类型的放电率映射成 3 个动作通道。"""

    def __init__(self, manifest, counts_by_type, n_neurons):
        self.entries = list(manifest["readouts"])
        self.by_type = {}
        for e in self.entries:
            self.by_type.setdefault((e["type"], e["side"]), []).append(int(e["index"]))
        self.rates = np.zeros(len(self.entries), np.float64)
        self.counts_by_type = counts_by_type
        self.n_neurons = n_neurons

    def type_rate(self, typ, side=None):
        idx = [i for i, e in enumerate(self.entries)
               if e["type"] == typ and (side is None or e["side"] == side)]
        if not idx:
            return 0.0
        return float(sum(self.rates[i] for i in idx))

    def decode(self, counts, seconds):
        if seconds <= 0:
            raise ValueError("需要正的时间窗")
        raw = np.asarray([counts[e["index"]] / seconds for e in self.entries], np.float64)
        self.rates = self.rates * np.exp(-seconds / 0.1) + raw * (1 - np.exp(-seconds / 0.1))
        turn = 0.10 * ((self.type_rate("DNa02", "R") - self.type_rate("DNa02", "L"))
                       + (self.type_rate("DNp20", "R") - self.type_rate("DNp20", "L")))
        forward = 0.25 * (self.type_rate("DNp09") - self.type_rate("MDN"))
        attack = any(counts[e["index"]] > 0 for e in self.entries if e["type"] == "MN9")
        # 动作单位：度/tic 与 cm/s，属摇杆增益，不是生物量
        return {"turn": float(np.clip(turn, -6, 6)),
                "forward": float(np.clip(forward, 0, 20)),
                "attack": bool(attack),
                "rates": {f"{e['type']}_{e['side']}": round(float(self.rates[i]), 2)
                          for i, e in enumerate(self.entries)}}


class MeasuredReadout(Readout):
    """按实测标定的读出（2026-11-24，见 00_archive 的 readout_candidates.json）。

    三条通道的来历各不相同，必须分开记：
    - turn：DNp20 右减左，实测左条/右条放电率 18.8/41.2 vs 28.8/8.8，
      方向正确、分离度约 10 Hz，是唯一"刺激→动作"成立的通道。
    - forward：DNpe017 右放电率驱动，实测亮度 0.2→0.8 时只从 23.8 涨到 26.2（10%），
      弱到只能算"有信号但不可靠"；DNp09 与 MDN 在本次仿真里几乎不放电，无法作为前进读出。
    - attack：MN9 放电，实测稀疏（多数 tic 为 0），只在特定情形触发。

    这三条都是工程摇杆标定，不是果蝇的运动语义。
    """

    TURN_GAIN = 0.10
    FORWARD_GAIN = 0.15

    def decode(self, counts, seconds):
        if seconds <= 0:
            raise ValueError("需要正的时间窗")
        raw = np.asarray([counts[e["index"]] / seconds for e in self.entries], np.float64)
        self.rates = self.rates * np.exp(-seconds / 0.1) + raw * (1 - np.exp(-seconds / 0.1))
        turn = self.TURN_GAIN * ((self.type_rate("DNa02", "R") - self.type_rate("DNa02", "L"))
                                 + (self.type_rate("DNp20", "R") - self.type_rate("DNp20", "L")))
        forward = self.FORWARD_GAIN * self.type_rate("DNpe017", "R")
        attack = any(counts[e["index"]] > 0 for e in self.entries if e["type"] == "MN9")
        return {"turn": float(np.clip(turn, -6, 6)),
                "forward": float(np.clip(forward, 0, 20)),
                "attack": bool(attack),
                "rates": {f"{e['type']}_{e['side']}": round(float(self.rates[i]), 2)
                          for i, e in enumerate(self.entries)}}


class InjectedReadout(MeasuredReadout):
    """显式注入读出（路线 a，2026-11-24）。

    turn 通道用 DNp20 右减左的**真实读出**（唯一已成立的通道）；
    forward/attack 通道因脑内视觉传播断裂（见 propagation_diagnosis.md），
    改用对目标细胞**注入电流**驱动，读其真实放电——这是"电刺激桥接上游通路"，
    不是"绕过脑手写动作"。二者必须分开标注，不得混为生理读出。

    注入语义（诚实边界，写死）：
    - 视觉 → turn：真读出（视觉经 ol 层 → DNp20 自然传导）。
    - 视觉 → forward/attack：上游断裂，由注入电流桥接；注入强度由画面亮度调制，
      宏观上仍保留"视觉→动作"因果，但中间一跳是电流而非突触。
    - decode() 返回的 `injected` 字段标明哪些通道是注入，供面板与日志如实显示。
    """

    def __init__(self, manifest, counts_by_type, n_neurons,
                 fwd_index=None, attack_indices=(), fwd_gain=0.15,
                 attack_rate_thresh=150.0, attack_window=3):
        super().__init__(manifest, counts_by_type, n_neurons)
        self.fwd_index = fwd_index            # 前进注入目标（神经元 index）
        self.attack_indices = tuple(int(i) for i in attack_indices)  # 攻击注入目标
        self.fwd_gain = float(fwd_gain)
        self.attack_rate_thresh = float(attack_rate_thresh)  # 攻击触发放电率阈值(Hz)
        self.attack_window = int(attack_window)
        # 3 tic 滑窗：attack 用窗口内放电率，把稀疏放电变稳定读数
        self._attack_hist = []

    def set_injection(self, forward_current, attack_current):
        """由 loop 每 tic 设置注入电流（pA 量级），供 StimBrain.add_stim 使用。
        返回 (indices, currents) 供调用方叠加。若 forward 与 attack 共用同一目标
        神经元，电流取两者较大值（高电流档覆盖低电流档，模拟"更强烈的运动命令"）。"""
        merged = {}
        if self.fwd_index is not None and forward_current != 0.0:
            merged[self.fwd_index] = float(forward_current)
        for i in self.attack_indices:
            if attack_current != 0.0:
                k = int(i)
                merged[k] = max(merged.get(k, 0.0), float(attack_current))
        return list(merged.keys()), list(merged.values())

    def decode(self, counts, seconds):
        if seconds <= 0:
            raise ValueError("需要正的时间窗")
        raw = np.asarray([counts[e["index"]] / seconds for e in self.entries], np.float64)
        self.rates = self.rates * np.exp(-seconds / 0.1) + raw * (1 - np.exp(-seconds / 0.1))
        # turn：真实读出，保持 MeasuredReadout 一致
        turn = self.TURN_GAIN * ((self.type_rate("DNa02", "R") - self.type_rate("DNa02", "L"))
                                 + (self.type_rate("DNp20", "R") - self.type_rate("DNp20", "L")))
        # forward：读注入目标细胞的真实放电率
        if self.fwd_index is not None:
            fwd_idx = [i for i, e in enumerate(self.entries) if int(e["index"]) == self.fwd_index]
            fwd_rate = sum(self.rates[i] for i in fwd_idx) if fwd_idx else 0.0
        else:
            fwd_rate = 0.0
        forward = self.fwd_gain * fwd_rate
        # attack：窗口内累计放电率超过阈值即触发（把稀疏/短促放电变稳定读数）
        if self.attack_indices:
            win_sum = sum(int(counts[i]) for i in self.attack_indices)
        else:
            win_sum = 0
        self._attack_hist.append(win_sum)
        if len(self._attack_hist) > self.attack_window:
            self._attack_hist.pop(0)
        # 窗口内平均放电率（Hz）超过阈值 → 触发攻击
        rate_hz = float(sum(self._attack_hist)) / (self.attack_window * seconds) if seconds > 0 else 0.0
        attack = rate_hz >= self.attack_rate_thresh
        return {"turn": float(np.clip(turn, -6, 6)),
                "forward": float(np.clip(forward, 0, 20)),
                "attack": attack,
                "injected": {"forward": True, "attack": True, "turn": False},
                "rates": {f"{e['type']}_{e['side']}": round(float(self.rates[i]), 2)
                          for i, e in enumerate(self.entries)}}


class CpgReadout(MeasuredReadout):
    """前进 CPG 门控读出（2026-11-25，见 vnc_cpg_verification.md）。

    turn 通道：DNp20 右减左真实读出（不变）。
    forward 通道：不再注入单个细胞，而是驱动"前进命令下行神经元"（idx=3625，
    449 条纯兴奋边直连 VNC 运动层），经真实连接组的 VNC 局部环（firing-rate
    阈值门控，见 live.vnc_cpg）算出 vnc_motor 集体 firing rate 作为前进读出。

    诚实边界：前进命令神经元被点亮的这一步，仍由外部意图（亮度门控）驱动，
    因为视觉→该下行神经元的传导在纯视觉下断裂（见 propagation_diagnosis.md）。
    但一旦被点亮，其后的 VNC 环动力学是连接组真实权重算出来的。
    """

    def __init__(self, manifest, counts_by_type, n_neurons, cpg, seed_index=0,
                 forward_gain=20.0, attack_indices=(), attack_rate_thresh=150.0,
                 attack_window=3):
        super().__init__(manifest, counts_by_type, n_neurons)
        self.cpg = cpg                      # VncCpg 实例
        self.seed_index = int(seed_index)   # cpg 内部 seed 位置（默认 nodes[0]）
        self.forward_gain = float(forward_gain)
        # attack 复用注入方案：DNpe017 高频放电触发（MN9 在 cb_motor 不放电）
        self.attack_indices = tuple(int(i) for i in attack_indices)
        self.attack_rate_thresh = float(attack_rate_thresh)
        self.attack_window = int(attack_window)
        self._attack_hist = []

    def set_intent(self, forward_intent):
        """由 loop 每 tic 设置前进意图强度（0..1），驱动 seed 并推进 CPG。"""
        b = np.zeros(self.cpg.N, dtype=np.float64)
        b[self.seed_index] = float(forward_intent)
        self.cpg.step(b, dt=1.0)
        return self.cpg.forward_rate()

    def set_attack_injection(self, attack_current):
        """由 loop 设置 attack 注入电流，返回 (indices, currents) 供 add_stim。"""
        if attack_current != 0.0 and self.attack_indices:
            return list(self.attack_indices), [float(attack_current)] * len(self.attack_indices)
        return [], []

    def decode(self, counts, seconds):
        if seconds <= 0:
            raise ValueError("需要正的时间窗")
        raw = np.asarray([counts[e["index"]] / seconds for e in self.entries], np.float64)
        self.rates = self.rates * np.exp(-seconds / 0.1) + raw * (1 - np.exp(-seconds / 0.1))
        # turn：真实读出，保持 MeasuredReadout 一致
        turn = self.TURN_GAIN * ((self.type_rate("DNa02", "R") - self.type_rate("DNa02", "L"))
                                 + (self.type_rate("DNp20", "R") - self.type_rate("DNp20", "L")))
        # forward：CPG 前进读出（vnc_motor 平均 firing rate 0..1 → 0..20）
        fwd_rate = self.cpg.forward_rate()
        forward = self.forward_gain * fwd_rate
        # attack：窗口内累计放电率超阈值触发（复用注入方案）
        if self.attack_indices:
            win_sum = sum(int(counts[i]) for i in self.attack_indices)
        else:
            win_sum = 0
        self._attack_hist.append(win_sum)
        if len(self._attack_hist) > self.attack_window:
            self._attack_hist.pop(0)
        rate_hz = float(sum(self._attack_hist)) / (self.attack_window * seconds) if seconds > 0 else 0.0
        attack = rate_hz >= self.attack_rate_thresh
        return {"turn": float(np.clip(turn, -6, 6)),
                "forward": float(np.clip(forward, 0, 20)),
                "attack": bool(attack),
                "cpg_forward_rate": round(float(fwd_rate), 4),
                "injected": {"forward": False, "attack": True, "turn": False},
                "rates": {f"{e['type']}_{e['side']}": round(float(self.rates[i]), 2)
                          for i, e in enumerate(self.entries)}}


def superclass_indices(superclass, names):
    """返回 {超类: 索引数组}，用于刺激分组。"""
    out = {}
    sc = np.asarray(superclass)
    for name in names:
        out[name] = np.flatnonzero(sc == name)
    return out


def readout_pool(superclass):
    """下行 + 运动神经元全集：以后要学权重时，读出头必须落在这里。"""
    sc = np.asarray(superclass)
    return np.flatnonzero(np.isin(sc, READOUT_SUPERCLASSES))


class ActionMap:
    """读出池 → 6 个动作通道的可训练映射（当前为固定随机初始化）。

    结构：每个动作通道对读出池取加权和，权重按"左右平衡"归一；
    后续用奖励/刺激学习时，可直接替换 W。
    """

    def __init__(self, pool_indices, sides, seed=0, n_actions=6):
        self.pool = np.asarray(pool_indices, np.int64)
        self.n_actions = int(n_actions)
        rng = np.random.default_rng(seed)
        side = np.asarray(sides)
        w = rng.normal(0, 0.02, size=(len(self.pool), self.n_actions)).astype(np.float32)
        for s in ("L", "R"):
            m = side[self.pool] == s
            if m.any():
                w[m] /= np.sqrt(m.sum())
        self.W = w
        self.rate = np.zeros(len(self.pool), np.float64)

    def step(self, counts, seconds):
        if seconds <= 0:
            raise ValueError("需要正的时间窗")
        raw = counts[self.pool] / seconds
        self.rate = self.rate * np.exp(-seconds / 0.1) + raw * (1 - np.exp(-seconds / 0.1))
        act = self.rate @ self.W
        return act.astype(np.float32)
