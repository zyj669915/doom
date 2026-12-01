# B · 求解器独立验证

**A 原 Numba FAIL；B 诊断唤醒封装 PASS；C Brian2 2.5.1 全量方程参考。** 三者共用 15 项输入 × 2 个 dt。A 有 18 项 FAIL（两步长各 9 项）。B 30/30 PASS，含 3 个留出图 × 两步长。失败日志和全轨迹见 [solver.log](solver.log)、[solver_summary.json](solver_summary.json)、[solver_trace.csv](solver_trace.csv)。先验见 [solver_plan.md](solver_plan.md)。

## 状态与执行语义

`D:\fly\doomfly\doom\engine.py:14–49,65–76` 使用 V/g/drive float32，refractory 为 int16 tick 倒计时。静息及 reset −52 mV，阈值严格 V>−45 mV。g 是有符号、衰减的突触状态，驱动是 mV 等效量；`brain.py` 注释的 pA 无校准换算。非不应期下：

```text
dV/dt = (-52 mV - V + drive + g) / (20 ms)
dg/dt = -g / (5 ms)
```

每 tick 先对活跃细胞倒计时，若归零则解析更新 V/g 后比较阈值，调度 1.8 ms 延迟。阈值检查之后递送到期事件，目标仍在不应期时弃写。最后对本 tick 新尖峰重置 V、g 及 2.2 ms 倒计时。归零 tick 可以积分和接收，正在同一 tick 放电的细胞的到达写入随后被 reset 清零。例子中 1.8 ms 自连在 2.2 ms 不应期内丢弃。活跃集初始是 retina、lamina、sugar 的并集，任一合格传入事件追加目标，原实现从无退出分支。V/g/ref 非静止与非零外驱动均无独立入集路径。

上游 `tests/test_doom_reference.py:6–52` 的历史 `atol=.002, rtol=0` 检验只有初始板层输入接受非零驱动，其他细胞靠事件唤醒，这解释了原用例通过与本次新增缺陷可以同时成立。本次 B 复用现有 Numba 事件核，先在帧/调用边界追加 `drive != 0 || V != -52 || g != 0 || refractory != 0` 的未激活细胞。C 使用 Brian2 自建全量积分器及其独立事件时钟。微图直接调用生产 Numba 核，绕过 `Brain` 文件读取和光低通，原生产构造器只支持 0.1 ms，0.05 ms 是低层检查。

## 首个分歧（dt=0.1 ms）

| 条件 | 事件时钟 / V 采样末端 | A V (mV) | B V (mV) | C V (mV) | 后果 |
|---|---|---:|---:|---:|---|
| 未入集 +3 mV 等效驱动 | tick 0 / 0.1 ms | −52.000000 | −51.985039 | −51.985039 | 30 ms 全部 0 spike，仍有子阈值积分错误 |
| 未入集 +30 mV 等效驱动 | tick 0 / 0.1 ms | −52.000000 | −51.850376 | −51.850375 | 45 ms 为 A/B/C = 0/6/6 spikes |
| 12 ms 后施加 +30 mV | tick 120 / 12.1 ms | −52.000000 | −51.850376 | −51.850375 | A/B/C = 0/4/4 spikes |
| 仅给未入集 V 初值 −48 mV | tick 0 / 0.1 ms | −48.000000 | −48.019951 | −48.019950 | A 保持非静息初始 V |
| 仅给未入集 g 初值 +8 mV | tick 0 / 0.1 ms | −52.000000 | −51.960499 | −51.960498 | A 的 g 不衰减 |
| 20 细胞 validation，孤立细胞 19 后置驱动 | tick 150 / 15.1 ms | −52.000000 | −51.875313 | −51.875312 | A/B/C 总计 5/7/7 spikes |

V、g 的 B 最大绝对误差在 0.1 ms 为 3.26×10⁻⁵、1.29×10⁻⁵ mV；在 0.05 ms 为 5.02×10⁻⁵、1.99×10⁻⁵ mV。B 与 C 的离散 spike、refractory 和待到期队列完全一致。事件孤立正/负、同时 E/I、延迟自连/不应期与恢复测试 A/B/C 一致；事件到达后的净 g 见 trace。20 细胞确定性重复逐位一致，按输入 phase 批处理与逐步端点及累计发放一致。无阈值共同时间采样的 0.1/0.05 ms B 最大差 2.67×10⁻⁵ mV；孤立事件与恒驱动前五 spike 时间本试参差 0 ms。该对齐不推广到一般递归轨迹。静息后再驱动时原细胞仍 flagged，本轮没有天然退出语义可检验。

生产 A 对从未入集的诊断注入给出假阴性。它对常规 retina/lamina 的影响须由真实输入 A/B 对照判定，两者本来就在初始集合。原全脑档案只可作现象线索，其旧的传播根因归纳不具归因资格。C 阶段使用独立且通过 B 的封装，并保留 A 对照。

## 候选改动与回滚

[candidate-stimbrain.patch](candidate-stimbrain.patch) 把同一入集条件放在本地 `StimBrain.step` 计算完外驱动之后。它不改 upstream 低层契约、不删边、不作自然输入增益调整。`git apply --check` 已通过，补丁本身只做上下文检查。实际运行的是 [drive_wakeup.py](drive_wakeup.py) 中的等价封装，经 [solver_oracle.py](solver_oracle.py) 与重放验证。任何新实例需在隔离副本应用并跑同一回归。生产未应用补丁，当前无回滚操作；未来测试副本撤销可用 `git apply -R <补丁>`，仅在先由本补丁建立的副本。
