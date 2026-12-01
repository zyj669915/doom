# TASK_STATUS（第三轮，2026-11-30）

执行方式：T24/T25 未单独启动 guard 任务，实际由 `t23_local.py` 一次运行产出三组结果（`causal_replay.csv`、`calibration.csv`、`hybrid_results.csv`），预算位在 `guard.py` 中已登记但未二次消耗。计算总时长 63.0 s（四个 guard 任务之和），远低于 90 min 预算；节省的时间用于分析，没有用于无目的扫描。

| 任务 | 状态 | 产物 | 结论 |
|---|---|---|---|
| T22 工作点与传播审计 | COMPLETED | `runs/t22_working_point/*` | VP 79.7% 无输入；净输入抑制占优；VNC 近乎断开 |
| T23 局部因果重放 | COMPLETED | `runs/t23_local/causal_replay.csv` | 靶细胞 ±30° 无可区分输入；抑制单独压灭 |
| T24 类型共享校准 | COMPLETED（随 t23） | `calibration.csv`、`configs/dynamics_calibration.json` | 36 组选择性 ≤0.45 mV；只提升发放率 |
| T25 混合动力学 | COMPLETED（随 t23） | `hybrid_results.csv` | C/D 饱和失稳；无候选通过 |
| T26 群体信息搜索 | COMPLETED | `runs/t26_information/neural_information.json` | 无可泛化位置/左右信号；未拟合读出 |
| T27 执行器验证 | COMPLETED | `runs/t27_actuator/actuator_validation.json` | 任务 14 tic 可达；神经命令差 24–55 倍 |

## NOT_RUN 清单与阻塞原因

| 未执行项 | 原因 |
|---|---|
| T25 ON/OFF 阶跃极性、潜伏期 | harness 只有三种稳态条件；需新采集 200 ms 亮/暗阶跃，预算外，不伪造结果 |
| 局部候选的全脑衍生模型验证 | 门禁要求“局部先通过”；A–D 均未通过选择性/稳定性，提前跑全脑无意义 |
| 容量受限读出训练 | T26 未过信息门槛；2 个条件拟合必过拟合 |
| 双侧闭环测试 | 无可靠双向命令；开环未验收 |
| 前进/攻击通道搜索 | 依赖转向读出；未满足 |
| 可玩版本 / GIF / 对照 | 无通过验证的控制器 |
| 正式长训 | 需负责人授权；门禁未满足；内部更新次数 0 |
| 1 ms 精确突触时序重建 | 现有捕获为 100 ms tic；需重新采集关键细胞，预算外 |

## 未改动项（红线核对）

- 官方连接组 `graph.npz`、冻结快照、生产默认参数未改。
- 未修改任何连接权重或递质符号。
- 未把参数校准写成“内部突触学习”。
- 未复用旧验证布局充当新验证。
- 第二轮失败记录完整保留。

## 资源

- 峰值 RAM / commit 均在 guard 的 1.5 / 2 GiB 内（见各 `resource.samples`）。
- 无越界写盘，产物全部在 `D:\doom\diagnostics\2026-11-30-visual-dynamics-r3`。
