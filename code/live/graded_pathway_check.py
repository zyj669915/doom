"""graded 传播核心验证（快速版）：证明"换 graded 后视觉信号能传到下行神经元"。

只跑视觉通路相关子图（ol_sensory/ol_intrinsic/visual_projection/visual_centrifugal
+ descending_neuron + vnc*），dt=20ms（flyvis 步长），加电压钳制防发散。
对比旧 spiking 模型的断裂（visual_projection 0.04% 放电、运动层全灭）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

BRAIN_ROOT = Path(r"D:\fly\doomfly")
GRAPH = BRAIN_ROOT / "outputs" / "doom" / "malecns_v1" / "graph.npz"
sys.path.insert(0, str(BRAIN_ROOT))

import pyarrow.feather as feather  # noqa: E402
from live.graded_params import build_params  # noqa: E402
from live.graded import _graded_advance  # noqa: E402

# 视觉通路的超类（子图范围）
PATHWAY_SC = ["ol_sensory", "ol_intrinsic", "visual_projection",
              "visual_centrifugal", "descending_neuron",
              "vnc_intrinsic", "vnc_motor", "vnc_efferent", "cb_motor"]


def main():
    g = np.load(GRAPH, allow_pickle=False)
    sc = g["superclass"]
    n = len(g["ids"])
    ptr = g["ptr"].astype(np.int64)
    post = g["post"].astype(np.int32)
    weight = g["weight"].astype(np.float32)
    retina = g["retina"]
    lamina = g["lamina"]

    # 子图神经元
    keep = np.isin(sc, PATHWAY_SC)
    keep_idx = np.flatnonzero(keep)
    keep_map = np.full(n, -1, np.int64)
    keep_map[keep_idx] = np.arange(len(keep_idx))
    print(f"子图神经元数: {len(keep_idx)}（视觉通路 + 下行 + 运动层）")

    # 只保留两端都在子图内的边
    keep_post = keep[post]
    pre_all = np.repeat(np.arange(n), np.diff(ptr))
    keep_pre = keep[pre_all]
    edge_ok = keep_pre & keep_post
    e_pre = pre_all[edge_ok]
    e_post = post[edge_ok]
    e_w = weight[edge_ok]
    print(f"子图边数: {len(e_pre)}")

    # 重编号
    s_pre = keep_map[e_pre]
    s_post = keep_map[e_post]
    nn = len(keep_idx)
    order = np.argsort(s_pre, kind="stable")
    s_pre = s_pre[order]; s_post = s_post[order].astype(np.int32); e_w = e_w[order].astype(np.float32)
    sptr = np.r_[0, np.cumsum(np.bincount(s_pre, minlength=nn))].astype(np.int64)

    # 参数
    df = feather.read_table(str(BRAIN_ROOT / "connectome_data" / "malecns_v1" /
                              "normalized" / "neurons.feather")).to_pandas()
    sc_all = df["superclass"].fillna("unassigned").astype(str).to_numpy()
    nt_all = df["neurotransmitter"].fillna("unclear").astype(str).to_numpy()
    bias, tau, sign = build_params(sc_all[keep_idx], nt_all[keep_idx], cell_type=None)
    print(f"参数: bias范围 {bias.min():.2f}~{bias.max():.2f}, 抑制神经元占比 {(sign<0).mean()*100:.1f}%")

    # 感光/板层在子图中的位置
    sub_retina = keep_map[retina]
    sub_retina = sub_retina[sub_retina >= 0]
    sub_lamina = keep_map[lamina]
    sub_lamina = sub_lamina[sub_lamina >= 0]
    print(f"子图内 retina {len(sub_retina)}, lamina {len(sub_lamina)}")

    # 读出神经元（descending_neuron 里的 DNp20/DNpe017/DNa02）
    ct_all = df["cell_type"].to_numpy()
    readout = {}
    for t in ["DNp20", "DNpe017", "DNa02", "DNp09", "MDN"]:
        idx = np.flatnonzero(ct_all[keep_idx] == t)
        if len(idx):
            readout[t] = idx
            print(f"  readout {t}: {len(idx)} 个")

    # 推进
    v = np.zeros(nn, np.float64)
    drive = np.zeros(nn, np.float64)

    def run_stim(lum_vec, steps=50, dt=20.0):
        v[:] = 0.0
        for _ in range(steps):
            drive.fill(0.0)
            drive[sub_lamina] = 0.3
            drive[sub_retina] = 3.0 * lum_vec
            _graded_advance(sptr, s_post, e_w, sign, bias, tau, v, drive, 1, dt, v_clip=5.0)

    n_retina_sub = len(sub_retina)
    print("\n=== graded 传播结果（dt=20ms, 50步=1000ms）===")
    for kind in ["dark", "uniform"]:
        lum = np.zeros(n_retina_sub, np.float32) if kind == "dark" else np.ones(n_retina_sub, np.float32)
        t0 = time.perf_counter()
        run_stim(lum)
        dt_elapsed = time.perf_counter() - t0
        # 各超类的整流电压均值
        parts = []
        for s in PATHWAY_SC:
            idx = np.flatnonzero(sc_all[keep_idx] == s)
            if len(idx):
                parts.append(f"{s.split('_')[0][:5]}={v[idx].mean():.3f}")
        print(f"  {kind:<8}: " + "  ".join(parts))
        print(f"      readout: " + "  ".join(f"{t}={v[i].mean():.3f}" for t, i in readout.items()))
        print(f"      (耗时 {dt_elapsed:.1f}s)")

    print("\n=== 左条 vs 右条（看 DNp20 的 turn 信号是否出现）===")
    for kind in ["left", "right"]:
        lum = np.zeros(n_retina_sub, np.float32)
        lum[:n_retina_sub // 2 if kind == "left" else n_retina_sub // 2:] = 1.0
        run_stim(lum)
        dn = readout.get("DNp20", np.array([], np.int64))
        dpe = readout.get("DNpe017", np.array([], np.int64))
        print(f"  {kind:<6}: DNp20={v[dn].mean():.3f}  DNpe017={v[dpe].mean():.3f}")


if __name__ == "__main__":
    main()
