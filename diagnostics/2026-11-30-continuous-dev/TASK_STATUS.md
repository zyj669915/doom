# 连续研发任务状态

|编号|状态|已交付及本轮停点|
|---|---|---|
|T01|VERIFIED|两条真 L1→Mi1 边完整进入记录。新实验确认工作点在 L1 阈值前断开。|
|T02|VERIFIED|隔离 A/D 代码、监视器、官方资产哈希、24×4 历史精确复现。原生 ViZDoom smoke 与独立关卡 smoke。|
|T03|EXPLORATORY / UNVERIFIED|合格柱的 A/B/C 探索性分析已保存。Mi1 四对覆盖门槛未通过，确认性结论保持 UNVERIFIED。|
|T04|INCONCLUSIVE|原 A、修复 D 和沿真实端点的局部 graded 试验。独立数值验证和 dt/2 通过，独立刺激的效果门槛未通过。|
|T05|FAILED（本工作点）|已追踪实际连接的 T4 多路 ON 与 T5 局部 OFF 候选，测 ON/OFF、方向、速度和对比。当前冻结 LIF 未恢复基础计算。|
|T06|NOT_RUN|当前模型未通过扩大局部动力学的依赖条件。保留观测到的候选下行和直接 VNC 的轨迹。无放大混合动力学。|
|T07|SUPPORTED / UNVERIFIED|静态像位置的 DNp20 转向。前进候选可测，独立前进、攻击信号仍未验证。|
|T08|PARTIAL|固定差分、两种 DN 组和、小型线性开发/验证及游戏实际扰动控制。移动标定得分为零，串扰未达到完整评价条件。|
|T09|VERIFIED（Level 0/1 工程基准）|视觉响应、包装 basic 和原创对比光标场景，固定成功判据、切分、六对照与数据。Level 2–6 NOT_RUN。|
|T10|FAILED（MVP-A） / NOT_RUN（MVP-B）|目标对准原型接入真实冻结神经动作，原创双侧 0/2，basic 有效侧 0/1。复合任务未运行。|
|T11|VERIFIED（基础设施 smoke）|RGB reset/step、奖励、指标、数据、checkpoint 及显式合格证据门槛。实际学习曲线 NOT_RUN。|
|T12|NOT_RUN（真实学习）|forward/attack 门槛未过。只验证独立 toy 权重规则和拒绝入口，真实更新 0。|
|L3-F|EXPLORATORY / NOT_RUN（正式图对照）|已复用 L1 相位干预。最小局部块 exact-contact 保度交换的可行性审计得到 0 个合法交换。没有放松空模型不变量或运行大图重连。|

[完整研发报告](DEVELOPMENT_REPORT.md) · [保护资产与原始工件](manifest.json)
