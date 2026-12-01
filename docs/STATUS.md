# 项目状态（2026-11-24）

## 入口在这里

```
主入口：D:\doom\code\live\loop.py
启动：
  cd D:\doom\code
  $env:PYTHONPATH='D:\doom\code'
  D:\fly\doomfly\.venv-neural\Scripts\python.exe -B -m live.loop --ticks 900
```

其他入口：

| 用途 | 命令（同样先设 PYTHONPATH） |
|---|---|
| 录动态画面 | `-m live.record --ticks 48 --size 620` |
| 只出单帧面板 | `-m live.preview --ticks 8` |
| 输入层自检 | `-m live.verify_input` |
| 驱动增益标定 | `-m live.calibrate_gain` |
| 视觉—动作通道验证 | `-m live.visual_control` |
| 刺激表（注入电流） | `-m live.stim_table` |
| 找可用的读出细胞 | `-m live.discover_readout` |

## 当前链路

```
ViZDoom 480×640 RGB
 → Retina：每眼 32×32 栅格，60% 宽视口、重叠 20%、右眼镜像翻转（与上游 prepare.py 一致）
          线性辐亮度 + 高斯接受角 σ≈2.6° + Hill(k=.35) + 慢适应 + 左右增益归一
 → StimBrain：冻结的 MaleCNS v1.0（166,700 神经元 / 25,582,938 边）
 → 读出（三种模式）：
    · MeasuredReadout：DNp20 右减左 → turn（真读出）；DNpe017 右 → forward；MN9 → attack
    · InjectedReadout（路线 a）：turn 真读出；forward/attack 注入 DNpe017 驱动（标注非生理）
    · CpgReadout（2026-11-25，forward 正解）：turn 真读出；forward 由"前进命令下行神经元
      (idx=3625) → 真实 VNC 环 firing-rate 门控"产生（见 vnc_cpg.py）；attack 注入 DNpe017
 → Game.act：vzd.make_action([turn, forward, attack], 1)
```

## 实测数字（都能复现）

| 事实 | 数字 |
|---|---|
| 输入自检 | 4/4 通过（左右驱动比 1.000、2048 格点、亮条峰值 8.0/21.9/35.6 有序、亮度阶梯 0.027→0.691 单调） |
| 转向分离（左条 vs 右条） | gain 20：−1.51（SNR 3.48）；gain 30：−1.97（SNR 3.49） |
| 对照：每眼半幅视口 | gain 20 时 −3.84（SNR 7.67）；重叠视口吃掉了约一半左右差异 |
| 转向通道 | 左条 turn −0.50、右条 +1.02；DNp20 右减左翻转 38.3 Hz |
| forward 通道 | 亮度调制约 10%，不单调；DNp09/MDN 不放电 |
| attack 通道 | MN9 稀疏，多数 tic 不触发 |
| 活跃神经元 | 约 8,000–10,000 / 166,700（5%） |
| 有响应的读出池细胞 | 4 个下行神经元（DNp20 L/R、DNpe017 L/R） |
| 脑图坐标覆盖 | 图节点 83.8% 有 somaLocation |
| 吞吐 | 1.1 s/tic @285.7 ms；0.39 s/tic @100 ms |

## 已经定下来的事

- 老师-学生 / 蒸馏路线废弃（观测空间不同，前提不成立），产物已归档删除。
- 顺序锁定：输入层 → 输出层可控性 → 实时可视化 → 再加内部权重学习。
- 第三视角身体：暂不做。
- 输入层：不用连接组原始 uv 当视网膜（3,335 个细胞只有 825 个互异位置），改人工栅格。
- 脑图：用真实 somaLocation 点云 + 真实放电率着色；不带坐标的 16.2% 不插值。

## "接口有效"的判据（可证伪，不许用"画面动了"代替）

背景：Patrick Mineault 拆解 Viral 果蝇游戏 demo 的结论是 *"we have not uploaded
flies"*——大多数 demo 没闭合"感觉→运动"环，靠噪声驱动随机活动接按键（他称
*random button mashing*）或大参数读出层学走聪明活，连接组是"装饰性、不吃力"的。
因此"画面在动"不是接口有效的证据，反而是他点名批评的假象。

**接口有效 = 同时满足以下四条，缺一不可：**

1. **因果方向正确**：注入电流 → 动作按预期方向改变（已有：DNp20 注入 turn +4.7/−7.4）。
2. **单调可调**：增益改变 → 行为幅度单调，存在不饱和的线性工作区（已有：gain 8→30）。
3. **闭环可存活**：冻结脑 + 固定读出，在真实场景的生存时长**显著高于随机动作基线与
   零动作基线**（未做，需先定义基线并跑分布对比）。
4. **通道完备**：turn/forward/attack 三条各 ≥1 条可用读出信号（**当前未满足**：forward、
   attack 无信号，接口严格说是"部分有效"，不能宣布"通了"）。

## 外部文献支撑（每一步都要有出处，防止走错方向）

| 来源 | 结论 | 对本项目的约束 |
|---|---|---|
| Mineault, "Are flies playing Beat Saber?" | 多数 demo 未闭合感觉→运动环；噪声/大读出层/手写规则都能造出"会玩"假象 | 接口判据不能是"画面动了"，必须有随机基线对照 |
| fabiononato/doomfly-rl | MaleCNS 49k + ViZDoom 三臂对照：真连接组 vs 保度重连 vs 无连接层，**无差异**；作者警告"读作 connectome-constrained RL agent，永不读作一只果蝇" | 保度重连是对照的硬标准；预期管理：接口通了也不等于连接组有用 |
| satyajit, "The fly connectome is a substrate, not a model" | 冻结拓扑 + 冻结权重 + 只训练读出（reservoir computing on connectome），**打乱接线结果一样** | **第三步"只改读出权重"正是这个已证"连接组无用"的组合**——第三步通过只说明接口可学，不说明连接组有贡献 |
| flyvis (TuragaLab) | 冻结拓扑、训练少量权重、预测 32 个真实细胞类型调谐 | "连接组有用"的金标准是预测真实神经数据，不是游戏得分 |
| Shiu et al., Nature 2024 | LIF 全脑模型，静息动力学 + 局部感觉激活沿解剖通路传播 | "活跃集积分"机制的源头，解释 forward 细胞为何不放电 |
| GraftBrain | 8 连接组拼接 + CX 环吸引子 + 蘑菇体，PPO 端到端 | 反例：把生物电路当可训练模块加进去，本质是 ANN 换初始化，非本项目路线 |

**结论（写死，防过度兴奋）：** 第三步（只改读出权重学习）通过 ≠ 连接组有用。
真正能说明"连接组有用"的，只有第四步（内部权重学习）完成后跑**保度重连对照**
并看到差异。这条认知有明确文献出处，不得因第三步通过而松口。

## 术语修正（2026-11-24）

- 之前文档里"闭环标定"用词不准。按 BCI/系统辨识定义（Jarosiewicz et al., Sci Transl Med
  2015；BMI 解码文献），标定 = 拟合"神经活动→运动意图"映射参数，分**开环标定**
  （脑不控制，用期望运动标签离线拟合）与**闭环标定**（脑已在控制，用目标方向反推意图）。
  本项目 `gain_calibration` / `readout_validation` 属**开环标定 + 刺激表验证**。
- 之前"接口上限"应作**接口可控性上限（controllability ceiling）**：冻结脑+固定读出能稳定
  驱动的最大行为幅度，不代表连接组有用。

## 四判据判定结论（2026-11-24 晚，详见 `00_archive/interface_verdict.md`）

| # | 判据 | 结果 | 证据 |
|---|---|---|---|
| 1 | 因果方向正确 | ✅ 成立 | DNp20 注入 turn 方向对；DNpe017 注入 forward 方向对 |
| 2 | 单调可调 | ✅ 成立 | DNpe017 注入 24→300pA 对应 107→384Hz，线性区良好 |
| 3 | 闭环可存活 | ✅ 成立（接口层面） | combat_survival：注入 400/400 满 vs 随机 259 vs 零动作 182 |
| 4 | 通道完备 | ⚠️ 部分成立 | turn 真读出成立；forward/attack 是注入驱动，非生理读出 |

**接口在"注入桥接假设"下有效，但通道完备判据（第 4 条）纯生理意义上未达成。**

**活跃集机制（决定性发现）**：引擎 `advance()` 只遍历 `active[]` 集合，活跃集初始只含
retina∪lamina∪sugar，新成员只能靠突触传导拉入。**给未激活神经元灌电流无效**。
- DNpe017_R（descending_neuron）视觉传导后进入活跃集，注入有效；
- MN9（cb_motor）活跃集 flag 恒 0，注入无效，**作废**。
- 修正：attack 改用 DNpe017_R 高频放电触发（与 forward 共用，电流分档 30pA→前进 / 160pA→开火），
  与上游 doomfly 作者 Wormuth 选择一致。

## graded 动力学尝试结论（2026-11-25，见 `00_archive/graded_attempt_verdict.md`）

用户质疑"不应该需要注入/CPG 补丁"，转向根治。三个决定性结论：

1. **连接组没断**：视觉→运动通路 189 万边（ol_intrinsic→visual_projection）+ 2.9 万
   （vp→descending）+ 26.6 万（descending→vnc）。之前"visual_projection 0.04% 放电"
   是 spiking 动力学把 graded 视觉细胞（lamina/medulla）当放电细胞，不是连接组断裂。
2. **直接换 graded 也失败**：MaleCNS 全脑递归图（平均出度 153 边、vnc_motor 纯兴奋
   正反馈）下，graded 不加防发散 → 电压炸到 7e15；加钳制 → 全体饱和到 5.0。
3. **flyvis 稳定靠三要素**（Nature 原文方法）：只做前馈视觉系统 + 训练 734 参数保证
   谱半径 <1 + 显式防发散正则（活动钳在 a=5）。MaleCNS 全脑都不具备。

正确方向 = **视觉层 graded + 运动层 spiking 混合模型**（生物学也对）。待实施。

## 还没解决（按优先级）

1. **forward/attack 无"真读出"，根因是传播断裂**（见 `00_archive/propagation_diagnosis.md`）：
   视觉信息在 visual_projection → 中枢脑 → VNC 断裂。当前用**显式注入**桥接（标注非生理）。
   **真读出的生路**：路线 b 诊断传播断裂（查权重/符号/静息动力学），或引入逐细胞电生理参数 /
   graded 动力学（Lappalainen et al. Nature 2024 的做法，工作量是重建视觉模型）。
   **2026-11-25 进展（CPG forward，见 `00_archive/vnc_cpg_verification.md`）**：
   forward 通道从"注入单个细胞"升级为"前进命令下行神经元(idx=3625) → 真实 VNC 环
   firing-rate 门控"。已验证：真实连接组里 idx=3625 有 449 条纯兴奋边直连 VNC 运动层，
   vnc_motor 间纯兴奋正反馈、抑制来自 vnc_intrinsic（标准 CPG 架构）。firing-rate 模型
   （sigmoid + bias=-4 + 兴奋增益2.0/抑制增益3.0）下，前进读出区分度 12 倍（激活 0.32 vs
   不激活 0.027）。**仍属"阈值门控"而非节律**，且"视觉→命令神经元"这一跳仍断裂（外部亮度
   门控），但前进信号第一次来自真实 VNC 环的集体动力学，而非单细胞注入。
2. **attack 通道**：已改用 3 tic 滑窗 + 放电率阈值（200Hz）判定，作用于 DNpe017 注入读数。
3. **闭环可存活基线**：✅ 已完成（combat_survival 三臂，见 `interface_verdict.md`）。
   关键教训：`defend_the_center` 只能 turn+attack 且三臂都能活满无区分度，**必须用 combat_survival**。
4. **视口对照**：`--viewport upstream|half` 两臂固定其余变量，量化视口对控制力的贡献。
5. **内部权重学习**（多巴胺/Hebbian/e-prop）：触发条件是 forward 和 attack 通道**同时成立真读出**；
   当前 forward 是 CPG 门控（仍需外部驱动 seed）、attack 仍是注入，故**不进入**。先做权重敏感性
   （±20% 看行为）、再做可学性（奖励→权重方向），最后才长训；完成后必须跑**保度重连对照**
   （见上"外部文献支撑"），否则不能声称连接组有贡献。

## 目录

```
D:\doom
├─ code\live\        loop.py(入口) retina.py brain.py brain_map.py readout.py view.py
│                    + verify_input / calibrate_gain / visual_control / stim_table
│                    + discover_readout / hop_distance / preview / record
├─ docs\             LIVE_LOOP.md（链路与参数） STATUS.md（本文件）
├─ data-reference\   brain-snapshot-v0（annotations.feather 等）
└─ 00_archive\2026-11-24\
   ├─ legacy_code_configs_docs.zip  旧代码/配置/文档（167 项）
   ├─ legacy-reference\             旧进度 json（teacher-log、evaluate…）
   ├─ legacy_root\                  旧 AGENTS.md / program.md / .clinerules
   ├─ 00_决策与进度.md  DELETE_MANIFEST.md
   └─ 各次验证输出：input_selftest / gain_calibration / readout_validation /
      visual_control / readout_candidates / live_demo_strip.png / live_demo.csv
```
