# T01 · pair 6 追踪结果

**VERIFIED · 类别 B，真实连接存在，源 L1 在本工作点下保持阈下。** 两份历史重放的 L1 捕获矩阵与当前 CSR 的全量入边相符。保持历史确认性结果 UNVERIFIED。

|眼|Mi1 body ID / graph index|Mi1 全部入边 / contacts|匹配 L1 body ID / graph index|直接 L1→Mi1|
|---|---|---:|---|---|
|左|43577 / 29998|80 / 398|36996 / 24182|87 contacts，−23.925001 mV 等效|
|右|45008 / 31250|89 / 418|36134 / 23421|88 contacts，−24.200001 mV 等效|

两只 Mi1 的注释均为 (27,31)，每只各有一条直接 L1 入边。两条边的源侧注释对应同眼，递质代理为 glutamate，符号是当前模型的负号。审计检查 bodyId 与 graph index 区别、column_mapping 的最强输入规则和事件矩阵行列。静态灰与原四个运动窗口在两个历史目录中，各目标 L1 源到达均为 0。新捕获对比与历史重放共同覆盖的 24 个 Mi1/Tm3，四个窗口中 V/g、drive、active、refractory 和 spike **逐位一致**，排除了本次记录改动导致上轮结论的解释。

新采集从生产到期队列读 R1 和全部背景，按不应期只统计允许写入的事件。以 left_0 为例，(27,31) 左右 L1 接受 R1 权重绝对和为 **2,560.80 / 3,543.93 mV 等效量**（800 ms 内跨事件累计），最大 V **−45.331 / −45.610 mV**，两侧尖峰 **0/0**。同窗邻柱 (27,32) L1 双侧各有一个尖峰，Mi1 收到 L1 权重绝对和 **26.125 / 18.975 mV 等效量**。以 right_0 重放得到同一发放对比。由此将断点定位于已接收 R1 的 L1 细胞至其 LIF 阈值输出之间。阈下动力学与真实果蝇受体响应的对应仍 **UNVERIFIED**。

[全部入边](runs/audit_pair/pair6_inbound.csv) · [索引、注释和历史事件矩阵](runs/audit_pair/pair6_audit.json) · [新轨迹指标](runs/local_dynamics/path_activity.csv) · [逐位复核](capture_parity.json)
