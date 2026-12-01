# MODEL_CANDIDATES — 本地动力学候选登记

所有候选都在独立副本内，仅作用于 60-presyn 局部回路（靶 VP 2585），**不是全脑结果**，也**未**进入游戏控制路径。

| ID | 名称 | 机制 | 参数来源 | 代码/配置 | 状态 |
|---|---|---|---|---|---|
| A | 修复后的冻结 LIF | 原 LIF，100 ms bin 事件重放，1 ms 积分 | 官方快照 | `t23_local.py` / `runs/t23_local/hybrid_results.csv` | 已测，未通过 |
| B | 类型共享校准 LIF | A + gain/τm/Vrest | `configs/dynamics_calibration.json` | 同上 | 已测，仅提升发放率 |
| C | 非尖峰连续电位+连续释放 | 膜电位直接积分，释放 sigmoid（Flyvis 风格） | 同上 | 同上 | 已测，数值不稳 |
| D | 连续视觉动力学 + 下游 LIF | 连续释放驱动 LIF | 同上 | 同上 | 已测，饱和 |

## 每个候选的定义

- **A**：`dv/dt = (Vrest − V)/τm + g * I_syn`，`I_syn` 由 presyn 100 ms 事件在 1 ms 步长上按指数衰减核注入；阈值 −50 mV，高于阈值记一次尖峰并重置。
- **B**：同 A，但 gain、τm、Vrest 换成 T24 选定值（gain 4、τm 4 ms、Vrest −45）。
- **C**：不产生离散尖峰，`release = sigmoid((V − θ)/k)`，V 参与下游计算；记录 release_mean 与饱和比例。
- **D**：C 的连续释放作为 LIF 的突触输入，下游 LIF 产生尖峰。

## 为何没有 E/F

任务允许“至少一个独立局部连续电位模型”，本轮已交付 C/D 两个；没有新增未经验证的候选来凑数。全脑验证（把局部候选放回完整连接组）**NOT_RUN**，原因见 `TASK_STATUS.md`：局部候选无一通过选择性门禁，按任务“局部通过后再全脑验证”的顺序，不应提前跑全脑。

## 证据边界

- D 的“连续视觉动力学”仅指靶细胞与其 presyn 的连续释放，不包含真实三阶反馈；不能称为完整 graded 模型。
- 所有候选保留真实接线端点（60 presyn 来自 `graph.npz`），未改权重或递质符号。
