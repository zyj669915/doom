"""graded 脑封装：加载 MaleCNS 图 + 参数表，对外提供与 StimBrain 兼容的 step。

与旧 brain.py(StimBrain) 的接口差异：
  - 用 GradedBrain 而非 doom.engine.Brain（graded 电位，非 spiking LIF）
  - step 返回整流电压 rates（而非放电 counts），供 readout 层用电压读出
  - 注入 stim 仍然有效，但现在不依赖"活跃集"——graded 模型所有神经元都积分，
    注入任何神经元（含 cb_motor）都能被读到（这是对旧"活跃集断裂"的直接修复）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

VENDOR = Path(r"D:\fly\doomfly")
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from .graded import GradedBrain  # noqa: E402
from .graded_params import build_params  # noqa: E402

NEURONS_FEATHER = VENDOR / "connectome_data" / "malecns_v1" / "normalized" / "neurons.feather"


def load_params(graph_path, neurons_feather=NEURONS_FEATHER):
    """从 neurons.feather 读 neurotransmitter + superclass，构建 (bias, tau, sign)。

    返回 (bias, tau, sign) 三个 float32 向量，长度 = 神经元数。
    """
    df = feather.read_table(str(neurons_feather)).to_pandas()
    g = np.load(graph_path, allow_pickle=False)
    n = len(g["ids"])
    assert len(df) == n, f"neurons.feather 行数 {len(df)} != 图神经元数 {n}"
    superclass = df["superclass"].fillna("unassigned").astype(str).to_numpy()
    neurotransmitter = df["neurotransmitter"].fillna("unclear").astype(str).to_numpy()
    bias, tau, sign = build_params(superclass, neurotransmitter, cell_type=df["cell_type"])
    return bias, tau, sign


class GradedStimBrain(GradedBrain):
    """在 GradedBrain 上补齐与 StimBrain 一致的注入接口（已含 add_stim/clear_stim）。"""

    def __init__(self, graph_path, bias=None, tau=None, sign=None, dt=1.0, gain=0.275,
                 auto_params=True):
        if auto_params and (bias is None or tau is None or sign is None):
            b, t, s = load_params(graph_path)
            bias = b if bias is None else bias
            tau = t if tau is None else tau
            sign = s if sign is None else sign
        super().__init__(graph_path, bias=bias, tau=tau, sign=sign, dt=dt, gain=gain)
