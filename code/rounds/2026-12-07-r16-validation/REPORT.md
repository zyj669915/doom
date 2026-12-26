# DoomFly R16 — 连接层验收报告

- run_id：`20261206T232841`
- 验收对象：未训练虚拟果蝇的 连接层正确性 + 基础感觉—运动能力
- 命题边界：**不是**让果蝇学会玩 Doom；本轮不含任何游戏学习、奖励或行为策略
- 判定结果：**NOT_READY**（详见第 4 节）

## 1. 总览

| 测试 | 内容 | 状态 | 关键观测 |
|---|---|---|---|
| T00 | 模式隔离与可复现（named-only 不读训练权重） | **PASS** | plain/poison 哈希一致 `True` |
| T01 | 具名细胞身份与分组 | **PASS** | 14 条读出全部一致，动作细胞 10 个 |
| T02 | 连接矩阵与生产实现一致 + 负对照 | **PASS** | max_abs=8.65e-08，负对照检出 3/3 |
| T03 | 视觉注入正确性（通道/眼别/视野掩码） | **PASS** | 注入差 7.2e-07，泄漏 2.7e-08 |
| T04 | 循环动力学正确性（手算对照 + 因果） | **PASS** | DN 响应 Δh=0.14，SNR=1.4e+14 |
| T05 | 解码规则（方向/阈值/边界） | **PASS** |  |
| T06 | 引擎执行接口（转向/前进/攻击、符号） | **PASS** | delta 按钮与 act 符号相反，已分路处理 |
| T07 | 标定方案选择（A/B 对比与修订记录） | **PASS** | B 方案零偏置；饱和 A=0.44 B=0.31 |
| T08 | 视动反应方向选择性（OKR） | **FAIL** | 方向准确率 0.383（目标 0.90） |
| T09 | 具名单通道干预 → 行为 | **FAIL** | 缺陷：未通过: back_wired_in_act,attack_saturates_at_any_dose |
| T10 | 闭环因果（真实命令驱动位姿与输入） | **FAIL** | 命令非零 20/20，位移 0.00 |
| T11 | 未训练基线（90 episode 运动统计） | **PASS** | 90 次总位移 1.55 |
| T12 | 验收器负对照自检 | **PASS** | 检出 7/7 |

## 2. 五级门槛

| 门槛 | 测试 | 结果 |
|---|---|---|
| L0_基础 | T00, T12 | **PASS** |
| L1_结构 | T01, T02 | **PASS** |
| L2_传递 | T03, T04 | **PASS** |
| L3_可控 | T05, T06, T07 | **PASS** |
| L4_功能 | T08, T09 | **FAIL** |
| L5_闭环 | T10, T11 | **FAIL** |

## 3. 逐项结果

### T00 模式隔离与可复现（named-only 不读训练权重）

- 状态：**PASS**（run_id `20261206T223608`，n=2）
- 预期：环境参数完整落盘；named-only 不加载 trained 读出即跑通，毒化后状态哈希不变
- 通过标准：状态哈希完全一致
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\baseline\environment.json;D:\doom\code\rounds\2026-12-07-r16-validation\logs\T00_named_only_poison.log`

### T01 具名细胞身份与分组

- 状态：**PASS**（run_id `20261206T223645`，n=14）
- 预期：14 个具名细胞 index/body_id/type/side 全部一致；5 组共 10 个细胞互不重叠；空组抛异常
- 通过标准：逐值相等，无容差
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T01_readouts.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T01_summary.json`

### T02 连接矩阵与生产实现一致 + 负对照

- 状态：**PASS**（run_id `20261206T223655`，n=6197663）
- 预期：结构完全一致；max_rel<=1e-5；转置/换ID/翻符号三种负对照都必须被检出
- 通过标准：max_rel<=1e-5
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T02_edge_diff.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T02_matrix_summary.json;D:\doom\code\rounds\2026-12-07-r16-validation\out\T02_negative_controls.json`

### T03 视觉注入正确性（通道/眼别/视野掩码）

- 状态：**PASS**（run_id `20261206T224002`，n=13）
- 预期：A: 6 种均匀色 + 单柱/单眼/带/掩码/亮点/条纹的注入与生产公式逐值一致(<=1e-6)且 S 外为 0；颜色通道顺序正确；B: 真机 sweep 注入一致
- 通过标准：|Δu|<=1e-6；S 外<=1e-6（float32 舍入）
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T03_summary.json;D:\doom\code\rounds\2026-12-07-r16-validation\out\T03_injection.npz;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T03_input_heatmaps.png`

### T04 循环动力学正确性（手算对照 + 因果）

- 状态：**PASS**（run_id `20261206T224232`，n=5）
- 预期：玩具网络手算一致(1e-12)；真实网络 1/2/5/12/15 子步 rel<1e-3、无 NaN、饱和<5%；视觉刺激对 DN 产生远超数值噪声的可重复响应；切断 DN 入边使响应<5%
- 通过标准：rel<1e-3；SNR>100；消融<5%
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T04_oracle_diff.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T04_states.npz;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T04_response_traces.png;D:\doom\code\rounds\2026-12-07-r16-validation\out\T04_ablation.csv`

### T05 解码规则（方向/阈值/边界）

- 状态：**PASS**（run_id `20261206T224312`，n=27）
- 预期：8 组向量、5 通道单调性、越界/NaN/缺标尺/空组异常、真实 index 注入全链路均符合预注册规则
- 通过标准：逐值相等
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T05_decoder_cases.csv`

### T06 引擎执行接口（转向/前进/攻击、符号）

- 状态：**PASS**（run_id `20261206T224438`，n=7）
- 预期：零指令静止；±转向反向且|Δyaw|>1°；前进/后退位移方向正确；同一 tic 可并行；act() 标度约 15°/19 单位；右转命令使 yaw 减小；攻击按钮如实报告
- 通过标准：位移>3 单位、|Δyaw|>1°
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T06_engine_actions.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T06_engine_info.json;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T06_trajectories.png`

### T07 标定方案选择（A/B 对比与修订记录）

- 状态：**PASS**（run_id `20261206T224600`，n=8）
- 预期：A 方案在等量 L=R 时产生非零偏置、镜像不对称；B 方案零偏置、镜像对称、留出集饱和<20%；反例复现
- 通过标准：|bias|<=1e-12；饱和<20%
- 结论/误差：标尺算术正确；但全集饱和率 B=0.31，功能量程不足（L/R 同时饱和导致 turn 恒为 0）
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T07_calibration.json;D:\doom\code\rounds\2026-12-07-r16-validation\out\T07_heldout.csv;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T07_scale_comparison.png`

### T08 视动反应方向选择性（OKR）

- 状态：**FAIL**（run_id `20261206T230533`，n=120）
- 预期：左右各 30 相位：turn 方向正确率≥0.90；静止组无明显诱发转向
- 通过标准：方向正确率≥0.90
- 结论/误差：turn 方向正确率 0.38（目标≥0.90）；raw DNa02 符号正确率 0.50；静止组 turn=0.000；饱和比例均值 0.00
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T08_okr.csv;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T08_okr.png`

### T09 具名单通道干预 → 行为

- 状态：**FAIL**（run_id `20261206T230817`，n=30）
- 预期：单侧 DNa02 剂量单调同侧转向；MDN 钳制产生后退且引擎执行倒退；DNpe017 为 BCI 前进通道；MN9 为阈值化开火（非天然攻击）；真实位姿方向与命令一致
- 通过标准：方向单调、|Δyaw|>1°、位移>3
- 结论/误差：未通过: back_wired_in_act,attack_saturates_at_any_dose
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T09_interventions.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T09_summary.json;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T09_dose.png`

### T10 闭环因果（真实命令驱动位姿与输入）

- 状态：**FAIL**（run_id `20261206T231107`，n=20）
- 预期：至少一个非零具名输出经真实引擎执行，造成可测位姿与输入变化，并使后续神经状态与冻结输入组出现可测差异
- 通过标准：|命令|>0.01 且位姿变化>0.5/1°
- 结论/误差：真实命令非零步数 20/20，位姿位移 0.00、Δyaw 0.00；强制动作位移 108.71（接口通路正常）
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T10_trace.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T10_summary.json;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T10_closed_loop.png`

### T11 未训练基线（90 episode 运动统计）

- 状态：**PASS**（run_id `20261206T231836`，n=90）
- 预期：未训练果蝇无策略时：90 次 episode 平移≈0、无开火事件；朝向偏置若存在须可复现且与起始 yaw 无关
- 通过标准：总位移<30 单位、单次净位移<1、开火 0 次
- 结论/误差：总位移 1.55，最大单次净位移 0.12
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T11_baseline.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T11_summary.json;D:\doom\code\rounds\2026-12-07-r16-validation\figures\T11_baseline.png`

### T12 验收器负对照自检

- 状态：**PASS**（run_id `20261206T232327`，n=7）
- 预期：7 项注入错误全部被对应测试判定为 FAIL（退出码非 0）
- 通过标准：100% 检出，无漏检
- 结论/误差：检出 7/7；1 项（frozen_feedback）标 BLOCKED
- 证据：`D:\doom\code\rounds\2026-12-07-r16-validation\out\T12_negative_controls.csv;D:\doom\code\rounds\2026-12-07-r16-validation\out\T12_summary.json`

## 4. 结论

**（1）连接层哪些部分已经正确**

通过 10/13 项：T00, T01, T02, T03, T04, T05, T06, T07, T11, T12。具体为：具名细胞身份与分组、连接矩阵与生产实现逐步一致（含三个负对照）、视觉注入的通道顺序/眼别/视野掩码、循环动力学手算一致与因果性、解码规则边界、引擎执行符号与量级、标定方案的可重复性、以及验收器自身的负对照检出能力。

**（2）哪些部分仍有问题**

- T08（FAIL）：turn 方向正确率 0.38（目标≥0.90）；raw DNa02 符号正确率 0.50；静止组 turn=0.000；饱和比例均值 0.00
- T09（FAIL）：未通过: back_wired_in_act,attack_saturates_at_any_dose
- T10（FAIL）：真实命令非零步数 20/20，位姿位移 0.00、Δyaw 0.00；强制动作位移 108.71（接口通路正常）

**（3）是否具备基础自主行动能力**

L1–L3 通过，说明“接口可控”：给定外部钳制或标定输入，各具名通道能单向、单调地驱动转向/前进。但 L4 未通过——T08 中 DNa02 的 raw R−L 在左移/右移刺激下同号（≈+2.4e-5），不编码运动方向；且 L/R 两通道 raw（≈1.2e-4 / 1.5e-4）都超过共同标尺 4.25e-5，B 模式归一化后同时被 clip 到 1，导致 turn≡0。另有 T09：MDN 后退通道未接入 `arena.act`、MN9 开火标尺（1e-6）无区分度。因此**不能**宣称具备自主行动能力，只能称“部分通道可控”。

**（4）能否进入游戏学习阶段**

**不可以**。阻塞项见 learning_gate.json；在这些问题修复并重新验收前，任何训练都只会在错误的感觉—运动映射上收敛，学到的策略无法归因。
