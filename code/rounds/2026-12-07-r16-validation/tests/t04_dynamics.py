"""T04 神经传播：单步 oracle、真实网络多步、因果传播与通路消融。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402


def toy_cases():
    """手工可算的 4 节点非对称玩具网络（含兴奋/抑制/零权/孤立/自环）。"""
    W = np.zeros((5, 5))
    W[1, 0] = 0.5     # 兴奋
    W[2, 0] = -0.25   # 抑制
    W[3, 1] = 0.4     # 二跳兴奋
    W[4, 4] = 0.3     # 自环
    # 节点 3 无入边以外连接 → 孤立检验
    cases = []
    alpha = 0.75
    Ws = csr_matrix(W)
    for name, h, u in [("zero", np.zeros(5), np.zeros(5)),
                       ("single", np.array([2., 0, 0, 0, 0]), np.zeros(5)),
                       ("nonzero_h", np.array([0., 1., -1., .5, 0]), np.zeros(5)),
                       ("with_u", np.array([2., 0, 0, 0, 0]), np.array([0., .5, 0, 0, 0])),
                       ("self_loop", np.array([0., 0, 0, 0, 1.]), np.zeros(5))]:
        expect = (1 - alpha) * h + alpha * np.tanh(W @ h + u)
        # 独立手写循环，逐个节点累加，不调用矩阵乘法
        manual = np.zeros(5)
        for i in range(5):
            z = 0.0
            for j in range(5):
                z += W[i, j] * h[j]
            manual[i] = (1 - alpha) * h[i] + alpha * np.tanh(z + u[i])
        got = r16.ref_step(Ws, u, h, substeps=1, alpha=alpha)
        cases.append(dict(name=name, h=h.tolist(), u=u.tolist(), expect=expect.tolist(),
                          manual=manual.tolist(), got=got.tolist(),
                          max_abs_manual=float(np.abs(manual - expect).max()),
                          max_abs_ref=float(np.abs(got - expect).max())))
    return cases


def main():
    # ---------- T04a ----------
    cases = toy_cases()
    toy_ok = all(c["max_abs_manual"] < 1e-12 and c["max_abs_ref"] < 1e-12 for c in cases)
    # 示例手算值
    hand = dict(node0=0.25 * 2 + 0.75 * np.tanh(0.0), node1=0.75 * np.tanh(1.0),
                node2=0.75 * np.tanh(-0.5))
    r16.json_dump(r16.OUT / "T04_toy_cases.json", dict(cases=cases, hand=hand, alpha=float(r16.ALPHA)))

    # ---------- T04b ----------
    arr, man, meta = r16.load_source()
    directions, eyez = r16.eye_directions()
    col, _ = r16.load_columns(arr, meta)
    ref = r16.Retina(arr, meta, directions, col)
    net = r16.prod_net()
    W = r16.build_W(arr)
    n = len(arr["neuron_body_id"])
    rng = np.random.default_rng(4109)
    # 20 个混合节点：高/低度、兴奋/抑制、左右侧、以及全部具名细胞
    rows, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows)
    named = np.array(sorted({int(i) for v in idx.values() for i in v}))
    indeg = np.asarray((abs(W) > 0).sum(0)).ravel()
    pick = list(named)
    for _ in range(20):
        cand = int(rng.integers(0, n))
        if cand not in pick and indeg[cand] > 0:
            pick.append(cand)
    pick = np.array(pick[:34])

    rgb = np.full((1, len(directions), 3), r16.NEUTRAL, np.float32)
    rgb[0, np.asarray(eyez["left_column"])] = (1, 1, 1)
    drive = ref.drive(rgb)
    h_prod = net.state(1)
    h_ref = np.zeros((n, 1))
    checks = []
    prev = (0, 0.0)
    for k in (1, 2, 5, 12, 15):
        while prev[0] < k:  # 逐子步推进，保证两者步数一致
            h_prod = net.step_rgb(rgb, h_prod, steps=1)
            h_ref = r16.ref_step(W, drive, h_ref, substeps=1)
            prev = (prev[0] + 1, 0.0)
        d = np.abs(h_prod[:, 0].astype(np.float64) - h_ref[:, 0])
        dm = d[pick]
        checks.append(dict(step=k, max_abs_all=float(d.max()), max_abs_pick=float(dm.max()),
                           rmse_pick=float(np.sqrt(np.mean(dm ** 2))),
                           rel=float(dm.max() / max(np.abs(h_ref[:, 0]).max(), 1e-12))))
    finite = bool(np.isfinite(h_prod).all())
    sat = float(np.mean(np.abs(h_prod) > 0.999))
    np.savez_compressed(r16.OUT / "T04_states.npz", h_prod=h_prod[:, 0], h_ref=h_ref[:, 0],
                        pick=pick, drive=drive[:, 0])
    r16.csv_dump(r16.OUT / "T04_oracle_diff.csv", checks)
    b_ok = (max(c["rel"] for c in checks) < 1e-3 and finite and sat < 0.05)

    # ---------- T04c 因果传播 ----------
    base_rgb = np.full((1, len(directions), 3), r16.NEUTRAL, np.float32)
    stim_rgb = base_rgb.copy()
    stim_rgb[0, np.asarray(eyez["left_column"])] = (1, 1, 1)
    u_base, u_stim = ref.drive(base_rgb), ref.drive(stim_rgb)

    def run(Wm, u, steps=15):
        h = np.zeros((n, 1))
        trace = []
        for _ in range(steps):
            h = r16.ref_step(Wm, u, h, substeps=1)
            trace.append(h[:, 0].copy())
        return np.array(trace)

    t_stim = run(W, u_stim)
    t_base = run(W, u_base)
    delta = t_stim - t_base
    dn, motors = net.dn, net.motors
    sig = dict(
        steps=15,
        dn_delta_l2=float(np.linalg.norm(delta[-1][dn])),
        dn_delta_max=float(np.abs(delta[-1][dn]).max()),
        named_delta=float(np.abs(delta[-1][named]).max()),
        motors_delta_l2=float(np.linalg.norm(delta[-1][motors])),
        whole_delta_l2=float(np.linalg.norm(delta[-1])),
        latency_first_nonzero=int(next((i + 1 for i, d in enumerate(delta) if np.abs(d[dn]).max() > 1e-9), -1)),
        det_repeat_max_diff=float(np.abs(run(W, u_stim) - t_stim).max()),
    )
    # 确定性模型：重复运行差异为 0，作为“数值噪声”基线
    sig["numerical_noise"] = max(sig["det_repeat_max_diff"], 1e-15)
    sig["snr"] = float(sig["dn_delta_l2"] / sig["numerical_noise"])

    # 通路消融：切断所有指向 DN 的入边 vs 同规模随机消融
    W_ab = W.tolil()
    W_ab[dn, :] = 0
    W_ab = W_ab.tocsr()
    nnz_dn = int(np.diff(W.indptr)[dn].sum())
    W_rand = W.copy().tocsr()
    flat_idx = rng.choice(W_rand.nnz, size=min(nnz_dn, W_rand.nnz), replace=False)
    W_rand.data[flat_idx] = 0
    t_ab = run(W_ab, u_stim)
    t_rand = run(W_rand, u_stim)
    ablation = [
        dict(condition="normal", dn_l2=float(np.linalg.norm(t_stim[-1][dn]))),
        dict(condition="ablate_all_DN_inputs", dn_l2=float(np.linalg.norm(t_ab[-1][dn]))),
        dict(condition="random_ablate_same_nnz", dn_l2=float(np.linalg.norm(t_rand[-1][dn]))),
    ]
    r16.csv_dump(r16.OUT / "T04_ablation.csv", ablation)
    ab_ok = ablation[1]["dn_l2"] < 0.05 * ablation[0]["dn_l2"]

    # 图：DN 与具名细胞的 Δh 曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#0b1218")
    for a in ax:
        a.set_facecolor("#0f1a22")
        a.tick_params(colors="#cfd8e3")
        for s in a.spines.values():
            s.set_color("#2a3b47")
    steps = np.arange(1, 16)
    ax[0].plot(steps, [np.abs(d[dn]).max() for d in delta], color="#2ef07a", label="DN |Δh|max")
    ax[0].plot(steps, [np.abs(d[named]).max() for d in delta], color="#e0453e", label="具名细胞 |Δh|max")
    ax[0].set_yscale("log"); ax[0].legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=8)
    ax[0].set_title("视觉刺激引起的前向差异（左眼白场 vs 中性）", color="#e8f0f6", fontsize=9)
    ax[1].plot(steps, [np.linalg.norm(d[dn]) for d in delta], color="#5aa9e6")
    ax[1].set_title("DN 群体 Δh 的 L2", color="#e8f0f6", fontsize=9)
    fig.tight_layout(); fig.savefig(r16.FIG / "T04_response_traces.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    c_ok = sig["dn_delta_l2"] > 100 * sig["numerical_noise"] and sig["latency_first_nonzero"] > 0

    status = "PASS" if (toy_ok and b_ok and c_ok and ab_ok) else "FAIL"
    reason = ""
    if not toy_ok:
        reason += "玩具 oracle 不一致;"
    if not b_ok:
        reason += f"真实网络多步超差(rel>{1e-3}) 或饱和 sat={sat:.3f};"
    if not c_ok:
        reason += f"因果响应未超噪声(snr={sig['snr']:.2e});"
    if not ab_ok:
        reason += "DN 入边消融未显著降低 DN 响应;"
    r16.result("T04", status,
               expected="玩具网络手算一致(1e-12)；真实网络 1/2/5/12/15 子步 rel<1e-3、无 NaN、饱和<5%；视觉刺激对 DN 产生远超数值噪声的可重复响应；切断 DN 入边使响应<5%",
               observed=dict(toy_ok=toy_ok, oracle=checks, finite=finite, sat=sat,
                             causal=sig, ablation=ablation, ablation_ok=ab_ok),
               n=5, tol="rel<1e-3；SNR>100；消融<5%", reason=reason,
               artifacts=[r16.OUT / "T04_oracle_diff.csv", r16.OUT / "T04_states.npz",
                          r16.FIG / "T04_response_traces.png", r16.OUT / "T04_ablation.csv"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())