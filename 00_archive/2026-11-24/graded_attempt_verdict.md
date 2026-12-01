# graded 动力学尝试：结论与边界（2026-11-25）

## 用户质疑（本轮的起点）

"不应该需要这个（注入/CPG 补丁），你再想想，参考别的项目。"

## 验证结论：用户是对的

### 1. 连接组本身没断（决定性证据）

向量化统计视觉→运动通路（MaleCNS v1.0 graph.npz）：

| 通路 | 边数 |
|---|---|
| ol_sensory → ol_intrinsic | 63,851 |
| ol_intrinsic → visual_projection | **1,898,506**（189 万） |
| visual_projection → descending_neuron | 28,999 |
| descending_neuron → vnc | 266,103 |

**通路是通的。** 之前"visual_projection 仅 0.04% 放电、运动层全灭"不是连接组断裂，
而是 spiking 动力学把 graded 视觉细胞（lamina/medulla）误当成放电细胞，信号在
视觉层就被掐死（活跃集机制 + 统一 LIF 参数）。

### 2. 但"直接换 graded"也会失败（新问题，已实测）

照 flyvis/Lappalainen 公式（τ·dV/dt = -V + b + Σ w·max(V_j,0) + x）在 MaleCNS
全脑/视觉通路子图（120,649 神经元、1,495 万边）上跑 graded：

- 不加防发散 → **电压爆炸到 7.36e15**（vnc_motor 纯兴奋正反馈环 + cb_intrinsic 32 万神经元）。
- 加电压钳制 v_clip=5.0 → **全体饱和到 5.0**（连暗屏都是 5.0，失去一切区分度）。

根因：MaleCNS 全脑是任意递归图，平均出度 153 条边（最大 11203），兴奋正反馈环
无数。graded 模型没有 spiking 的阈值/refractory 天然限幅，所以要么发散要么饱和。

### 3. flyvis 为什么不发散（从 Nature 原文方法找到的答案）

Lappalainen et al. Nature 2024 方法里明确写了防发散正则项：

> "optimized the shared resting potentials... with respect to a regularization
>  function... to encourage... non-zero and non-exploding activity"
>  R(V) 把活动钳在 a=5 附近（γ=1 鼓励 >a，δ=0.01 鼓励 <a，λ_V=0.1）。

flyvis 稳定靠三件事，MaleCNS 全脑都不具备：
1. **只做视觉系统**（前馈为主，721 column 的局部连接），不是全脑递归图；
2. **训练 734 个参数**（含每对类型的突触强度 α），保证谱半径 < 1；
3. **显式防发散正则**。

## 正确的、诚实的结论

| 我之前给你的 | 判定 |
|---|---|
| 显式注入 | ❌ 治标，绕开"spiking 掐死 graded 视觉细胞"的根因 |
| CPG 门控 | ❌ 治标，绕开视觉→运动断裂 |
| **直接全脑换 graded** | ❌ 治根但引入发散/饱和（全脑递归图天然不稳定） |

**真正缺的、且别人都做了的那一步：**
> 把**视觉层**（ol_sensory/ol_intrinsic/visual_projection，即真正 graded 的部分）
> 换成 graded 动力学 + 按 cell_type 的参数 + 防发散，让视觉信号传到下行神经元；
> 对**递归运动层**（cb_intrinsic/vnc 环）保留 spiking（其阈值/refractory 天然防发散）。
> 这是一个"视觉 graded + 运动 spiking"的混合模型，也是生物学上对的（视觉层确实
> 是 graded，运动层确实是 spiking）。

## 下一步（待用户确认）

1. **混合模型**：视觉层 graded（解决断裂）+ 运动层 spiking（防发散），看 forward
   通道能否第一次从视觉自然传导到运动读出。
2. 若混合模型也难（因为 visual_projection → descending → vnc 这一段仍是递归），
   则退回到已被上游承认的事实：**turn 通道本就是通的**，forward 的"自然传导"在
   当前 MaleCNS 全脑 + 无逐细胞参数的前提下，本质是 flyvis 级别的工作量
   （重建视觉模型 + 训练 734 参数 + 防发散正则），不是"补丁"能解决的。
