# R14：彩色全景、左右转向和非战斗导航验证

日期：2026-12-06。承接 R13 的真实 MaleCNS 稀疏 RNN，固定内部连接和权重，仅拟合 VNC 运动读出。

## R15 接口修复（保留 R14 原始实验和权重）

R14 已由另一运行环境完成真实 Doom 训练：`actual_doom_train/report.json` normal 3/3 到达、blank 0/3、停止 0/3、无目标不停。原合成读出不能直接迁移。真实 R14 覆盖 1666/1771，非 1771/1771；实际引擎记录以该报告和项目文档第 12 节为准。

本次 R15 修复：`forward_to()` 使用比例幅度、暖机后 1 tic 脉冲及每次静止后实测反馈；小角度脉冲符号按 world-error / signed-rate 转换，采用 1 tic 细调；默认 FOV 120（实际读取 CAMERA_FOV 验证，`R14_FOV=90` 可复核旧角度）；所有采样输出附 `visible_mask`，L1/L2/L3/R8p/R8y 对未观测柱的直接 drive 强制为 0，显示填充值取中性 96/255。训练、评价、演示和镜像检查入口全部传递掩码。

修复后已通过 7 项独立回归测试。当前执行环境再次尝试真实 Doom 初始化时仍发生 `Failed to create message queues`（权限拒绝），所以尚未取得修复后的真实停止结果。不要把离线检查或旧 R14 结果冒充 R15 实测。`r15_interface_audit.json` 仅审计真实连接图及冻结读出的输入，不是游戏成绩。

在已经成功运行 R14 的环境中，**先做执行器探针，再用完全相同的 R14 Doom 权重重放，不重训**：

```powershell
$r14 = 'code/rounds/2026-12-06-doom-vision-r14'
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
& $py -B "$r14/test_r14.py"
& $py -B "$r14/actuator_probe.py" --output "$r14/r15_actuator_actual"
& $py -B "$r14/replay_frozen.py" "$r14/actual_doom_train" "$r14/r15_frozen_actual"
& $py -B "$r14/turn_check.py" "$r14/actual_doom_train" "$r14/r15_frozen_actual/turn_check.json" --engine doom
```

冻结重放记录原来的四个独立测试布局、30 步、原权重 SHA-256，包含 normal/blank/no_edges 三组，并额外记录原始未裁剪动作、请求距离、实际位移、每步脉冲及严格静止指标。只有修复接口后的 stop 仍 FAIL，才进入增加停止样本的下一轮训练。FOV 和掩码改变输入分布，因此冻结重放是诊断而非保证性能改善。

以下保留 R14 最初的合成预检背景与方法，非当前运行状态。

**R14 初次执行记录：** 本执行环境自定义场景和官方 `basic.cfg` 当时在 `DoomGame.init()` 失败。`synthetic_pilot` 是独立合成环境预检，绝不是 Doom 运行结果；后续真实结果见上方 R15 更新。

## 视觉及颜色

- R13 是灰度输入。R14 保留 RGB24 三通道；RGB 转线性后，L1/L2/L3 接收蓝绿色宽带亮度近似；真实 R8p 接蓝色代理、R8y 接绿色代理。输入 5,266 个真实 L 神经元（启用 R13 的 840 个映射候选）、330 个 R8p、481 个 R8y。R7p/R7y 对紫外敏感：普通 RGB 不具备 UV 测量，故不伪造该输入；未明确亚型及偏振相关感光器也不作虚假驱动。
- 色谱依据：[The spectral sensitivity of Drosophila photoreceptors](https://doi.org/10.1038/s41598-020-74742-1)。当前是可计算的色谱代理，非真实光谱模型或天然色觉验证。
- 18 相机投影（六个水平角 × 三个俯仰角）直接为每个眼柱选最居中的有效 RGB 射线。不复制屏幕边缘。`test_r14.py` 的理想相机几何测试覆盖全部 1,771 个眼柱，并区分左右颜色。实际 Doom 相机覆盖、位置漂移和俯仰角必须由 `probe_doom.py` 通过后才能宣称成功。
- Doom 相机扫描只转向和俯仰，扫描前等待惯性衰减，之后恢复姿态，审计相机位置与姿态误差，并要求全部眼柱覆盖。扫描会消耗游戏 tic，所以仅用于静态无战斗环境，不适用于动态怪物场景。
- 动作仅提供转向和前进（以及扫描用俯仰），没有攻击按钮。真实引擎转向符号由实际 yaw 响应校准，正模型输出定义为向左。

## 验证结果

模型输入只含每眼柱 RGB，无目标位置、相对角度、距离、障碍几何或深度。训练教师使用几何标签，但执行阶段不调用教师；训练与评估种子分别 81920、92822。控制器只读取 708 个真实 VNC motor 状态。24 个训练布局，8 个独立测试布局，44 步上限；其中 6 个有目标、2 个无目标。

| 指标 | 合成预检 |
|---|---:|
| 到达 | 6/6 |
| 末五步稳定停止 | 4/6 |
| 障碍到达且无碰撞/无堵塞 | 2/2 |
| 无目标静止 | 2/2 |
| 遮蔽视觉到达 | 0/6 |
| 禁用突触到达 | 0/6 |
| 另设镜像目标 ±12/20/30/40 度，首次有效转向正确 | 8/8 |

`synthetic_pilot/turn_check.json` 同时报告双色等 L 通道亮度的探针。关闭 R8 通道，DN/VNC 状态差异接近浮点误差；启用颜色后，分别为 L2 距离约 0.00963、0.000160。说明颜色信息可沿真实连接进入运动相关群体，但不代表已证明分类能力。

停止未全面通过，两个到达案例在最后五步仍有明显位移。因此不能把完整运动能力标为已通过。障碍验证只有两个独立案例，不能外推复杂环境。

## 真实 Doom 的执行命令

在能够正常创建 ViZDoom 进程通信队列的环境内，先做快速实测，成功后才运行训练/评估：

```powershell
$r14 = 'code/rounds/2026-12-06-doom-vision-r14'
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
& $py -B "$r14/test_r14.py"
& $py -B "$r14/probe_doom.py" --output "$r14/actual_probe"
& $py -B "$r14/experiment.py" --engine doom --output "$r14/actual_doom" --train 24 --test 8 --train-horizon 24 --horizon 44 --steps 5
& $py -B "$r14/turn_check.py" "$r14/actual_doom" "$r14/actual_doom/turn_check.json" --engine doom
```

每条真实 Doom 实验会独立生成静态无战斗 WAD，目标为绿色墙面标记，障碍为红色阻挡面；不会包含怪物或攻击逻辑。`probe_doom.py` 会核验真实相机色彩左右位置、正负转向、前进、恢复静止，任何不一致均直接失败。
