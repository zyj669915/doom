# FLYGM_CODE_AUDIT

## 访问结果

| 入口 | 结果 |
|---|---|
| `https://anonymous.4open.science/r/flygm` | HTTP **401**，body `{"error":"not_connected"}`；重试与代理均失败 |
| `https://sites.google.com/view/flygm` | 连接超时（Google 站点，本机网络不可达） |
| `https://lnsgroup.cc/research/FlyGM/` | 可访问（项目页）：给出任务、架构、对比实验 |
| arXiv 2602.17997 v1/v2/v3 | 可访问，含 Algorithm 1 |

**结论：官方代码未能获取，BLOCKED。** 未使用 `sulialiyev004-png/fly_GM` 等第三方仓库，未伪造源码。

## 从论文/项目页核实的结构（用于借鉴，不是复现）

- 节点：**139,246** 个神经元（19,262 afferent / 118,496 intrinsic / 1,488 efferent）。
- 图为**无向/有向无权**连接（项目页明确“unweighted, directed graph”）；权重矩阵 W 在 Algorithm 1 中出现，但正文以拓扑为主。
- 每步：`x̃=Enc(x)` → afferent gate `tanh(W_g[H_a, x̃]+b_g)` → `M=W H` → 每个节点共享 MLP `f_ψ([M_v, η_v])` → decoder `Dec(H[V_e])`。
- 每个神经元有 intrinsic descriptor η_v；参数共享，不为每条边独立大矩阵。
- 任务是 MuJoCo 生物力学果蝇的全身运动，不是 Doom；连接组与 MaleCNS 不同（数组索引不可复用）。
- 对比：Erdős–Rényi 随机图、度保持重连、MLP；结论是连接组有更高样本效率。

## 对我们工程版的直接启示

1. 用真实拓扑 + **共享参数**，不为 2558 万边分配高维权重。
2. 输入只进 afferent 节点（我们的 photoreceptor / 视叶柱），输出只从 efferent（下行/VNC 运动）读出。
3. 节点描述子可用细胞类型/侧别/度数，避免每个节点独立大表。
4. 必须做重连对照，否则无法说“拓扑有贡献”。

## 状态

- 代码获取：BLOCKED（401）。
- 架构审计：PASS（基于官方论文与项目页）。
- 官方实现复现：NOT_RUN（无源码）。
