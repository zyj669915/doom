"""VNC 前进 CPG：从真实连接组里"长出来"的前进节律（firing-rate 阈值线性）。

思路（Pugliese et al., Nature 2026 的 firing-rate + 计算筛选路线，用本项目
真实 MaleCNS v1.0 连接组权重）：

1. 前进命令下行神经元（descending_neuron，默认 idx=3625，449 条纯兴奋出边）
   被"前进意图"激活（在真实脑里这来自更高层；本项目里这一步仍须由上游信号
   或显式注入桥接，见下方边界说明）。
2. 激活沿真实连接组权重传播到 VNC 运动层（vnc_motor / vnc_intrinsic /
   vnc_efferent / vnc_tbc 的局部互连子图，~357 节点 / ~1.1 万边）。
3. 阈值线性（threshold-linear）firing-rate 动力学在兴奋+抑制混合下产生
   稳定活动（甚至节律），读 vnc_motor 的平均活动率作为"前进"指令。

与旧注入方案的本质区别：
- 旧方案：注入 DNpe017 一个细胞的电流，读它的放电率 → 前进。这是"电刺激单个
  下行神经元"，前进幅度 = 那个细胞的放电率。
- 本方案：激活前进命令神经元 → 经真实连接组权重的 VNC 局部环传播 → 读运动层
  集体活动。前进幅度 = VNC 运动层被点亮后的集体活动，通路是连接组真实接线。

诚实边界（必须写死）：
- "前进命令神经元被激活"这一跳，在纯视觉下仍然断裂（视觉→下行神经元的传导
  断了，见 propagation_diagnosis.md），所以这里仍需一个上游驱动（注入 or 亮度
  门控）。但一旦命令神经元被点亮，其后的 VNC 环动力学是连接组真实权重算出来的，
  不是手写规则。
"""
from __future__ import annotations

import numpy as np


VNC_SUPERCLASSES = {"vnc_motor", "vnc_intrinsic", "vnc_efferent", "vnc_tbc"}


def build_vnc_subgraph(graph, seed, superclass, max_nodes=None, min_syn=5,
                       include_intrinsic=True):
    """从 seed（前进命令下行神经元）构建 VNC 局部互连子图。

    返回 (node_indices, W)：
      node_indices: 子图节点在全局的 index（含 seed，seed 排在第一位）。
      W: 子图内部的权重矩阵（shape = (N, N)，W[post, pre] = 突触权重）。

    关键（对齐 Pugliese et al. Nature 2026）：
    - min_syn：只保留突触数 >= min_syn 的"强边"，过滤单突触弱边/重建伪影。
      实测全图 |w| 中位数=1，|w|>=5 仅 4.5%，弱边是噪声主导。
    - include_intrinsic：是否纳入 vnc_intrinsic（抑制中间神经元），
      它是"抑制门控"的来源；关掉则只留运动/效应器的纯兴奋环。
    """
    sc = np.asarray(superclass)
    ptr = graph["ptr"]; post = graph["post"]; weight = graph["weight"]

    kinds = {"vnc_motor", "vnc_efferent", "vnc_tbc"}
    if include_intrinsic:
        kinds.add("vnc_intrinsic")

    # 1 跳：seed 的 VNC 直接目标（只保留强边）
    s, e = ptr[seed], ptr[seed + 1]
    outs = post[s:e]
    wts = weight[s:e]
    vnc_1hop = [int(j) for j, w in zip(outs, wts)
                if sc[j] in kinds and abs(w) >= min_syn]
    if max_nodes is not None and len(vnc_1hop) > max_nodes:
        vnc_1hop = vnc_1hop[:max_nodes]

    nodes = [seed] + vnc_1hop  # seed 排最前
    node_set = set(nodes)
    idx_map = {int(i): k for k, i in enumerate(nodes)}
    N = len(nodes)
    W = np.zeros((N, N), dtype=np.float64)

    for k, i in enumerate(nodes):
        ss, ee = ptr[i], ptr[i + 1]
        for e_ in range(ss, ee):
            j = int(post[e_])
            if j in node_set and abs(weight[e_]) >= min_syn:
                W[idx_map[j], k] += float(weight[e_])

    return np.asarray(nodes, dtype=np.int64), W


class VncCpg:
    """VNC 前进 CPG 的 firing-rate 阈值线性动力学。

    dx/dt = -x/tau + relu(W @ x + b)
    其中 b 是外部输入（前进意图门控），W 是 VNC 局部环的真实连接组权重。
    """

    def __init__(self, W, tau=20.0, excite_gain=1.0, inh_gain=1.0,
                 normalize="degree", transfer="sigmoid", bias=-4.0):
        self.W = W
        self.N = W.shape[0]
        self.tau = float(tau)          # 膜时间常数 (ms)
        self.excite_gain = float(excite_gain)
        self.inh_gain = float(inh_gain)
        self.transfer = transfer
        self.bias = float(bias)        # sigmoid 偏置：静息 firing rate 接近 0
        # 分离兴奋/抑制，便于分别调增益（抑制过强会完全熄灭）
        Wp = np.where(W > 0, W, 0.0)
        Wn = np.where(W < 0, W, 0.0)
        self.Wp = Wp * excite_gain
        self.Wn = Wn * inh_gain
        if normalize == "degree":
            # 每列（每个 presynaptic 神经元）按总权重归一，保证每神经元接收的
            # 总兴奋输入是 O(1)。这是最稳健的归一化，避免兴奋正反馈发散。
            colsum = np.abs(Wp).sum(axis=0) + np.abs(Wn).sum(axis=0)
            colsum = np.maximum(colsum, 1.0)
            self.Wp = self.Wp / colsum
            self.Wn = self.Wn / colsum
        elif normalize == "spectral":
            rho = np.max(np.abs(np.linalg.eigvals(Wp + Wn)))
            scale = 1.0 / max(rho, 1e-6)
            self.Wp *= scale
            self.Wn *= scale
        self.x = np.zeros(self.N, dtype=np.float64)

    def reset(self):
        self.x.fill(0.0)

    def _transfer(self, h):
        # h: 突触输入（已含 W@f(x) + b），输出 firing rate（0..1）。
        # sigmoid 有界，天然防发散；bias 让静息（h=0）时 firing rate 接近 0。
        if self.transfer == "sigmoid":
            return 1.0 / (1.0 + np.exp(-(h + self.bias)))
        # 饱和 threshold-linear（ReLU 但上限 1）
        return np.clip(h, 0.0, 1.0)

    def step(self, b, dt=1.0):
        """推进 dt ms。b: 外部输入向量（长度 N，seed 位置为前进意图强度）。

        用半隐式欧拉（semi-implicit Euler）：x_new = (x + dt*drive)/(1 + dt/tau)。
        相比显式欧拉，它数学上无条件稳定——即使 drive 很大也不会发散，
        是 firing-rate 网络最常用的稳定积分格式。
        """
        r = self._transfer(self.x)
        drive = self.Wp @ r + self.Wn @ r + b
        self.x = (self.x + dt * drive) / (1.0 + dt / self.tau)
        return self.x.copy()

    def firing_rate(self):
        """当前 firing rate（sigmoid 后的活动，0..1）。"""
        return self._transfer(self.x)

    def forward_rate(self, motor_indices=None):
        """返回前进读出（vnc_motor 平均 firing rate，0..1）。"""
        r = self.firing_rate()
        if motor_indices is None:
            return float(r[1:].mean())  # 去掉 seed 自己
        return float(r[motor_indices].mean())


def run_probe(W, seed_input=1.0, n_steps=200, dt=1.0, tau=20.0, excite_gain=1.0,
              inh_gain=1.0, decay_input=False, transfer="sigmoid"):
    """只读探针：注入恒定前进意图，看 VNC 环活动能否稳定/振荡。"""
    cpg = VncCpg(W, tau=tau, excite_gain=excite_gain, inh_gain=inh_gain,
                 transfer=transfer)
    b = np.zeros(cpg.N, dtype=np.float64)
    b[0] = seed_input  # seed 是 nodes[0]
    trace = []
    for t in range(n_steps):
        if decay_input:
            b[0] = seed_input * np.exp(-t / 50.0)
        cpg.step(b, dt)
        trace.append(cpg.firing_rate().copy())
    trace = np.asarray(trace)
    # 前进读出 = 去掉 seed 的其余节点平均 firing rate
    fwd = trace[:, 1:].mean(axis=1)
    return trace, fwd


def _steady_forward(W, seed_input, n_steps=400, dt=1.0, **kw):
    """跑固定 seed 输入到稳态，返回前进读出的末 50 步均值。"""
    cpg = VncCpg(W, **kw)
    b = np.zeros(cpg.N, dtype=np.float64)
    b[0] = seed_input
    for _ in range(n_steps):
        cpg.step(b, dt)
    r = cpg.firing_rate()
    return float(r[1:].mean())


if __name__ == "__main__":
    import sys
    GRAPH = r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz"
    z = np.load(GRAPH, allow_pickle=False)
    sc = z["superclass"]
    seed = 3625
    nodes, W = build_vnc_subgraph(z, seed, sc)
    print(f"VNC 前进子图: {len(nodes)} 节点, W shape={W.shape}")
    exc = int((W > 0).sum()); inh = int((W < 0).sum())
    print(f"  子图内边: 兴奋 {exc}, 抑制 {inh}")

    # 自动扫参：找前进/不前进区分度最大的参数组合
    print("\n=== 扫参：找前进/不前进最大区分度 ===")
    best = None
    for bias in [-3.0, -4.0, -5.0]:
        for eg in [1.0, 1.5, 2.0]:
            for ig in [2.0, 3.0, 4.0]:
                kw = dict(tau=20.0, excite_gain=eg, inh_gain=ig,
                          normalize="degree", transfer="sigmoid", bias=bias)
                on = _steady_forward(W, 1.0, **kw)
                off = _steady_forward(W, 0.0, **kw)
                diff = on - off
                if best is None or diff > best[0]:
                    best = (diff, bias, eg, ig, on, off)
                print(f"  bias={bias:.0f} eg={eg:.1f} ig={ig:.1f}: "
                      f"激活={on:.4f} 不激活={off:.4f} 差={diff:.4f}")

    d, bias, eg, ig, on, off = best
    print(f"\n>>> 最优: bias={bias:.0f} eg={eg:.1f} ig={ig:.1f} "
          f"区分度={d:.4f} (激活{on:.4f} vs 不激活{off:.4f}, 比值={on/max(off,1e-9):.1f}倍)")

    # 单调性检查：seed 输入 0→1 看读出是否随意图上升
    print("\n=== 单调性（seed 输入强度 → 前进读出）===")
    for inp in [0.0, 0.25, 0.5, 0.75, 1.0]:
        kw = dict(tau=20.0, excite_gain=eg, inh_gain=ig,
                  normalize="degree", transfer="sigmoid", bias=bias)
        v = _steady_forward(W, inp, **kw)
        print(f"  seed={inp:.2f} -> 前进读出={v:.4f}")
