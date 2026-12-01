"""graded 动力学参数表：从 MaleCNS 的 neurotransmitter + cell_type 映射到
flyvis/Lappalainen 式 graded 模型的每神经元静息电位 b 与时间常数 tau。

背景（为什么需要这个文件）：
  旧的 engine.py 用"统一 LIF + 放电（spiking）"近似整个脑，但果蝇视觉系统的
  lamina/medulla 神经元用 graded 电位（连续电压 + 整流释放）传信号，基本不放电。
  用 spiking 模型套它们 → 信号在 visual_projection 就断（实测仅 0.04% 放电，
  运动层全灭）。本文件给每个神经元赋 b/tau/突触符号，让 graded 引擎能跑。

公式（flyvis/Lappalainen Nature 2024，见 CAOS_FlyCNS docs/models/03_graded.md）：
    tau_i_eff * dV_i/dt = -V_i + b_i + sum_j w_ij * max(V_j, 0) + x_i(t)
    w_ij = sign(t_j -> t_i) * N_ij * alpha
    （突触前释放 ∝ max(V,0)，整流；无放电，无 refractory）

参数来源与诚实边界：
  - 突触符号：MaleCNS 的 neurotransmitter（ACh+；GABA/谷氨酸/组胺-；unclear 用 +1，
    与 doomfly/transmitters.py 同一粗粒度约定）。这是"快速递质符号假设"，非受体生理。
  - 静息电位 b、时间常数 tau：flyvis 只对视觉层 64 个细胞类型训练了这些参数，
    对 MaleCNS 的 11751 个 cell_type 无法一一对应。这里采用"按超类 + 按递质"的
    保守默认值（视觉层用 flyvis 量级，其余用中性默认），并显式记录哪些是默认值。
  - 因此本模型是"graded 动力学骨架 + 近似参数"，目标是先验证"换动力学能否让
    视觉→运动传播恢复"，不是宣称生物学参数已标定。
"""
from __future__ import annotations

import numpy as np

# 递质 → 突触符号（粗粒度快速递质假设，与 doomfly/transmitters.py 一致）
NT_SIGN = {
    "acetylcholine": +1.0,
    "dopamine": +1.0,        # 快速近似：多巴胺不是快速递质，但保留边且取兴奋（记录在案）
    "octopamine": +1.0,      # 同上：单胺类，快速近似取兴奋
    "serotonin": +1.0,       # 同上
    "gaba": -1.0,
    "glutamate": -1.0,
    "histamine": -1.0,
    "unclear": +1.0,
    "None": +1.0,
    None: +1.0,
}

# 静息电位 b 与时间常数 tau 的默认值。
# flyvis 训练值：b ∈ [-1.41, 2.63]（中位数 0.53）；tau 多数 <20ms，
# 慢类型 C2=239ms / Tm2=136ms / C3=67ms。这里按超类给保守默认，视觉层取 flyvis 量级。
# 单位约定：b 无量纲（flyvis 的归一化电压），tau 单位 ms。
SUPERCLASS_BIAS_TAU = {
    # 视觉层：graded 主导，静息略正（flyvis 中位数 0.53 附近），tau 取慢视觉型
    "ol_sensory": (0.5, 20.0),
    "ol_intrinsic": (0.0, 20.0),
    "visual_projection": (0.0, 40.0),   # LC/Tm 类较慢
    "visual_centrifugal": (0.0, 40.0),
    # 中枢脑
    "cb_intrinsic": (0.0, 20.0),
    "cb_sensory": (0.5, 20.0),
    "cb_motor": (0.0, 20.0),
    "cb_endocrine": (0.0, 40.0),
    "cb_sensory_tbc": (0.5, 20.0),
    # 下行 / 运动 / 神经索
    "descending_neuron": (0.0, 20.0),
    "ascending_neuron": (0.0, 20.0),
    "sensory_ascending": (0.5, 20.0),
    "vnc_intrinsic": (0.0, 20.0),
    "vnc_motor": (0.0, 20.0),
    "vnc_efferent": (0.0, 20.0),
    "vnc_sensory": (0.5, 20.0),
    "vnc_endocrine": (0.0, 40.0),
    "vnc_tbc": (0.0, 20.0),
    "vnc_sensory_tbc": (0.5, 20.0),
    "ENS": (0.0, 20.0),
    "unassigned": (0.0, 20.0),
}
DEFAULT_BIAS = 0.0
DEFAULT_TAU = 20.0

# 感光（retina）与板层（lamina）在 graded 模型里是被直接驱动的"输入细胞"，
# 它们的静息电位略正，保证整流后能向下一层释放。
RECEPTOR_BIAS = 0.5
LAMINA_BIAS = 0.0


def build_params(superclass, neurotransmitter, cell_type=None,
                 nt_sign_override=None):
    """构建每神经元的 (bias, tau, sign) 三元组。

    返回：
      bias : float32[n]   每神经元静息电位
      tau  : float32[n]   每神经元时间常数 (ms)
      sign : float32[n]   每神经元"作为突触前"的符号（graded 引擎按 pre 的 sign 乘权）
    """
    n = len(superclass)
    sc = np.asarray(superclass, dtype="U64")
    nt = np.asarray([str(x) for x in neurotransmitter], dtype=object)
    bias = np.full(n, DEFAULT_BIAS, np.float32)
    tau = np.full(n, DEFAULT_TAU, np.float32)
    sign = np.ones(n, np.float32)

    for s, (b, t) in SUPERCLASS_BIAS_TAU.items():
        m = sc == s
        bias[m] = b
        tau[m] = t

    for i, s in enumerate(nt):
        sign[i] = float(NT_SIGN.get(s, +1.0))
        if nt_sign_override is not None and s in nt_sign_override:
            sign[i] = float(nt_sign_override[s])

    return bias, tau, sign


def transmitter_sign_vector(neurotransmitter):
    """只算递质符号向量（供 graded 引擎的 edge sign 使用）。"""
    nt = [str(x) for x in neurotransmitter]
    return np.asarray([float(NT_SIGN.get(s, +1.0)) for s in nt], np.float32)
