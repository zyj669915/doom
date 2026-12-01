"""graded 传播诊断：验证换 graded 动力学后，视觉信号能否穿过 visual_projection
传到运动层（vnc_motor/vnc_efferent/cb_motor），对比旧 spiking 模型的断裂。

用法（先设 PYTHONPATH=D:\\doom\\code）：
  python -m live.graded_diagnose
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BRAIN_ROOT = Path(r"D:\fly\doomfly")
GRAPH = BRAIN_ROOT / "outputs" / "doom" / "malecns_v1" / "graph.npz"
sys.path.insert(0, str(BRAIN_ROOT))
sys.path.insert(0, str(ROOT / "code"))

from live.graded_brain import GradedStimBrain, load_params  # noqa: E402

# 关键超类（沿视觉→运动通路）
PATHWAY = ["ol_sensory", "ol_intrinsic", "visual_projection", "visual_centrifugal",
           "descending_neuron", "vnc_intrinsic", "vnc_motor", "vnc_efferent", "cb_motor"]

# 读出的下行/运动神经元（与旧 readout 一致，用于看"动作信号"有没有出现）
READOUT_TYPES = ["DNa02", "DNp20", "DNpe017", "DNp09", "MDN", "MN9"]


def make_stimulus(n_retina, kind):
    """构造感光响应。kind: uniform(全亮) / left(左亮) / right(右亮) / dark(全黑)。"""
    r = np.zeros(n_retina, np.float32)
    if kind == "uniform":
        r[:] = 1.0
    elif kind == "left":
        r[:n_retina // 2] = 1.0
    elif kind == "right":
        r[n_retina // 2:] = 1.0
    elif kind == "dark":
        pass
    return r


def main():
    print("=== 加载 graded 参数表 ===")
    t0 = time.perf_counter()
    bias, tau, sign = load_params(GRAPH)
    print(f"参数表加载 {time.perf_counter()-t0:.1f}s；bias 范围 {bias.min():.2f}~{bias.max():.2f}，"
          f"tau 中位数 {np.median(tau):.1f}ms，抑制神经元(sign=-1)占比 {(sign<0).mean()*100:.1f}%")

    g = np.load(GRAPH, allow_pickle=False)
    superclass = g["superclass"]
    n = len(g["ids"])

    # 预解析：神经元索引 -> 超类，以及读出的神经元索引
    import collections
    sc_idx = {}
    for s in PATHWAY:
        sc_idx[s] = np.flatnonzero(superclass == s)

    # 读出神经元 index：需要从 neurons.feather 拿 cell_type
    import pyarrow.feather as feather
    df = feather.read_table(str(BRAIN_ROOT / "connectome_data" / "malecns_v1" /
                              "normalized" / "neurons.feather")).to_pandas()
    ct = df["cell_type"].to_numpy()
    readout_idx = {}
    for t in READOUT_TYPES:
        readout_idx[t] = np.flatnonzero(ct == t)
        print(f"  readout {t}: {len(readout_idx[t])} 个神经元")

    print("\n=== graded 传播诊断（每条件静置 500ms，dt=1ms）===")
    brain = GradedStimBrain(GRAPH, dt=1.0, gain=0.275)
    n_retina = len(brain.retina)

    header = f"{'条件':<10}" + "".join(f"{s.split('_')[0][:6]:>10}" for s in PATHWAY)
    print(header)
    print("-" * len(header))
    for kind in ["dark", "uniform", "left", "right"]:
        resp = make_stimulus(n_retina, kind)
        # 静置到稳态：跑多个 step（每次 100ms）
        brain.v[:] = 0.0
        brain.luminance[:] = 0.0
        for _ in range(10):
            brain.step(resp, 100.0, retina_gain=1.0)
        rates = brain.rates()
        # 统计各超类的"整流后电压和"（代表该层被激活的总强度）
        row = f"{kind:<10}"
        for s in PATHWAY:
            idx = sc_idx[s]
            if len(idx):
                act = rates[idx].sum()
                row += f"{act:>10.1f}"
            else:
                row += f"{'n/a':>10}"
        print(row)

    print("\n=== 读出神经元整流电压（左条 vs 右条，看 turn 信号）===")
    for kind in ["left", "right"]:
        resp = make_stimulus(n_retina, kind)
        brain.v[:] = 0.0
        brain.luminance[:] = 0.0
        for _ in range(10):
            brain.step(resp, 100.0, retina_gain=1.0)
        rates = brain.rates()
        parts = []
        for t in READOUT_TYPES:
            idx = readout_idx[t]
            if len(idx):
                parts.append(f"{t}={rates[idx].mean():.3f}")
        print(f"  {kind:<6}: " + "  ".join(parts))

    print("\n=== 注入测试：cb_motor(MN9) 现在能被读到吗（旧模型活跃集断裂处）===")
    mn9 = readout_idx.get("MN9", np.array([], np.int64))
    if len(mn9):
        brain.v[:] = 0.0
        brain.clear_stim()
        brain.add_stim(mn9, 3.0)  # 注入电压级驱动
        for _ in range(5):
            brain.step(np.zeros(n_retina, np.float32), 100.0)
        r = brain.rates()
        print(f"  MN9 注入后整流电压: {r[mn9].mean():.4f}（>0 说明 graded 下注入有效，旧 spiking 下恒 0）")
    else:
        print("  无 MN9 神经元")


if __name__ == "__main__":
    main()
