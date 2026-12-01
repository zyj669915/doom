# EXTERNAL_MODEL_REVIEW

## 结论

CAOS_FlyCNS 已在独立目录成功安装（commit `a9814adeb56749a972274c1ec0803166e0a990a4`，版本 0.7.0，MIT），官方 graded / flyvis 测试实际通过；其核心论断在本项目真实连接组上得到独立复现：**分级（graded）视叶把光信号送进了视觉投射、下行和 VNC 运动神经元**，而全 LIF 版本（E1）看不见。这正是我们前两轮 79.7% VP 无输入的结构性原因。

## 下载与安装

- 源码：https://github.com/fsantibanezleal/CAOS_FlyCNS 深度 1 克隆；Git 全局代理 `127.0.0.1:7897` 失效，清空代理后直连成功。
- 依赖极小：`numpy>=1.26`；可选 `release`（pyarrow/pandas）、`gpu`（torch）、`parity`（brian2）。
- 独立 venv（Python 3.13.18）安装 `.[dev,release]` 成功；`pip check` 无冲突。
- 未安装 torch（无 CUDA）、未安装 brian2（parity 可后补）。

## 官方测试（实际运行，不放宽容限）

| 测试 | 结果 | 说明 |
|---|---|---|
| `pytest --collect-only` | 155 项收集 | 实际数量 |
| `tests/test_graded.py` + `test_flyvis_ensemble.py` | **4 passed, 2 skipped** | 跳过：1 需 torch；1 需 flyvis 提取目录 `E:/_Datos/destello/models/flyvis-1.2.0` |
| `tests/test_graded_parity.py` | **2 skipped** | 同上，缺 `responses-000`；官方未随包提供参考轨迹 |
| 其余数据测试（`*_data.py`） | 未跑 | 需 13 GB 官方 release 表 |

**不能把“安装成功”说成“科学功能验证成功”**。上表只证明代码可运行；功能验证见 `VISUAL_REPRODUCTION.md` / `WHOLE_CNS_PROPAGATION.md`。

## 许可证与资产

- 代码 MIT；flyvis 50 套预训练参数随包，附 flyvis MIT 许可；MaleCNS 数据 CC BY 4.0，未在本仓库重分发。

## 与 FlyGM 的关系

FlyGM（arXiv 2602.17997）是把全脑连接组当作图结构控制器、用深度强化学习训练运动策略。官方项目页未给出可下载代码入口；GitHub 检索仅见一个来源不明的同名第三方仓库 `sulialiyev004-png/fly_GM`，**未使用、未冒充官方**。本轮只做方法级最小验证设计，见 `FLYGM_ARCHITECTURE.md`。

## 实际新增（本轮）

- `build_lite_graph.py`：用现有资产构造 CAOS 可读的 166,700 节点 / 25,582,938 边图（不冒充官方编译版）。
- `build_optic_lobe.py`：真实 MaleCNS 接线 + flyvis 参数的分级视叶（101,219 单元）。
- `run_graded_visual.py`、`run_hybrid.py`：视觉与全脑传播实验。
- `visual_bridge.py`、`doom_caos_loop.py`、`render_panel.py`：Doom 适配器与闭环。
