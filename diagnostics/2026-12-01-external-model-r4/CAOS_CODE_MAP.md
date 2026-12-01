# CAOS_CODE_MAP

Commit `a9814adeb56749a972274c1ec0803166e0a990a4`。每个条目来自实际源码，不是 README 猜测。

| 功能 | 源文件 | 类/函数（实际签名要点） | 输入 → 输出 | 我们如何接入 |
|---|---|---|---|---|
| 编译产物读取/校验 | `src/flycns/compiled.py` | `Compiled(directory, manifest, arrays)`、`read_compiled(directory, verify=True)` | 目录 → 带 SHA-256 校验的数组字典 | 直接构造 `Compiled`（数组来自现有资产） |
| MaleCNS 表编译 | `src/flycns/release/malecns_v1.py` | `retained`、`resolve_transmitter`、`sign_of`、`side_of`、`build_csr`、`build_columns`、`assign_photoreceptors` | 4 张 feather → 图数组 | 复刻其列/侧/符号规则，但不跑 13 GB 表 |
| 双眼柱映射 | `src/flycns/eyes.py` | `build_eyes(column_side, column_hex, column_kind, geometry)`、`measure_geometry`（需 syn-points） | 列坐标 + 几何 → 每柱方向 | 本轮**未用官方 eye**；用 `visual_bridge.py` 的工程近似 |
| flyvis 参数加载 | `src/flycns/flyvis.py` | `load_ensemble(directory=None)`、`FlyvisEnsemble`（65 类型 / 604 对 / 50 网络） | 包内 bin → 参数 | `load_ensemble()`，model 0 |
| flyvis 晶格网络 | `src/flycns/flyvis.py` | `lattice_network(lattice, ensemble, model)` | 晶格 + 参数 → `GradedNetwork` | 缺 lattice-000，未运行 |
| 连续电位积分 | `src/flycns/dynamics/graded.py` | `GradedNetwork(bias, time_const_s, source, target, weight, input_neuron, input_column, n_columns)`；`GradedReference.step/steady_state/run` | 状态 + 每柱强度 → 活动 | 直接使用 |
| 连续释放/桥接 | `src/flycns/dynamics/hybrid.py` | `build_hybrid(graph, lobe, params, bridge_gain_hz)`；`HybridReference.run(intensity, ...)` | 图 + 视叶 → 尖峰 + graded | 直接使用，β=100 |
| 尖峰 LIF | `src/flycns/dynamics/lif.py` | `LIFParams(v0=-52, v_th=-45, t_mbr=20, tau=5, w_syn=0.275)`；`LIFReference` | CSR → `Run.spike_counts()` | 通过 hybrid 间接使用 |
| 真实视叶参数迁移 | `src/flycns/optic_lobe.py` | `build_optic_lobe(graph, ensemble, model, rules)`、`TransferRules`、`_split_ct1`、`_stand_ins`、`unit_directions` | `Compiled` + 参数 → `OpticLobe` | 直接使用，model 0，capped 规则 |
| 稳定器 | `src/flycns/dynamics/lif.py` | `stabilised_weights(...)` | — | 本轮未启用（E2 原版） |
| 官方视觉测量 | `scripts/measure_optic_lobe.py`、`scripts/measure_whole_cns.py` | — | 全脑/视叶 → 指标 | 未运行（需官方编译数据） |

## 关键方程（graded，实际 `graded.py`）

`tau * dV/dt = -V + b + Σ_j w_ij * max(V_j, 0) + I_col`

`b` 与 `tau` 按类型共享；`w` 是有效突触效能。**状态变量不是旧 LIF 的绝对 mV**，不能把 −52 mV 直接代入。

## 与旧管线的接口差异

- CAOS 把 graded 与 spiking 分成两套引擎，每 5 ms / 0.1 ms 各走一步；旧管线全脑统一 LIF。
- CAOS 的桥接参数 β（spikes/s per release unit）是唯一自由参数；旧管线没有这一层。
- CAOS 的 `OpticLobe` 明确区分 real unit、stand-in、CT1 分室；旧管线没有这些标记。

## 未能复现的官方路径

- `lattice_network` / `test_graded_parity`：需要 flyvis 官方提取（`responses-000`、`lattice-000`），未随包提供，且需另行下载 flyvis 训练数据。
- `build_eyes`：需要 `measure_geometry` 读取 13 GB syn-points，本轮未下载。
