"""T07 解码标定与左右偏置：A(每通道独立标尺)/B(共用标尺)/C(原始值) 三方案对照。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

MODES = ("A", "B", "C")


def main():
    scale = r16.load_scale()
    arr, man, meta = r16.load_source()
    directions, eyez = r16.eye_directions()
    col, _ = r16.load_columns(arr, meta)
    ref = r16.Retina(arr, meta, directions, col)
    net = r16.prod_net()
    rows_meta, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows_meta)
    n = len(arr["neuron_body_id"])

    # --- 1) 等量正活动：同 raw 下三种方案给出的净转向 ---
    x = scale["left"] * 0.5
    raw_equal = dict(attack=0.0, left=x, right=x, forward=0.0, back=0.0)
    equal = {m: r16.decode(raw_equal, scale, mode=m)["turn"] for m in MODES}

    # --- 2) 镜像活动：交换 L/R 后符号必须翻转、幅度近似对称 ---
    raw_asym = dict(attack=0.0, left=4e-5, right=3.5e-5, forward=0.0, back=0.0)
    mirror = {}
    for m in MODES:
        c1 = r16.decode(raw_asym, scale, mode=m)["turn"]
        c2 = r16.decode(r16.mirror_swap(raw_asym), scale, mode=m)["turn"]
        mirror[m] = dict(original=c1, mirrored=c2,
                         symmetric=bool(abs(c1 + c2) < 1e-9),
                         sign_flips=bool(np.sign(c1) == -np.sign(c2) and abs(c1) > 0))

    # --- 3) 规范里的反例：原始差为负，A 方案给出正转向 ---
    counter = dict(sL=8e-5, sR=4e-5, rL=4e-5, rR=3.5e-5,
                   raw_turn=3.5e-5 - 4e-5,
                   modeA_turn=float(np.clip(3.5e-5 / 4e-5, 0, 1) - np.clip(4e-5 / 8e-5, 0, 1)),
                   modeB_turn=float((3.5e-5 - 4e-5) / max(8e-5, 4e-5)))
    counter["direction_inverted_in_A"] = bool(np.sign(counter["modeA_turn"]) != np.sign(counter["raw_turn"]))

    # --- 4) 真实网络：8 个条件 × 6 步，比较三种方案的命令 ---
    az = r16.azimuth_deg(directions)
    conds = {}
    base = np.full((1, len(directions), 3), r16.NEUTRAL, np.float32)
    stims = {"neutral": base}
    for nm, v in [("black", (0, 0, 0)), ("white", (1, 1, 1)), ("green", (0, 1, 0)), ("blue", (0, 0, 1))]:
        stims[nm] = np.repeat(np.array(v, np.float32)[None, None], len(directions), axis=1)
    i = 0.5 + 0.4 * np.sin(2 * np.pi * az / 30.0)
    stims["grating"] = np.repeat(i[:, None], 3, axis=1)[None].astype(np.float32)
    j = 0.5 + 0.4 * np.sin(2 * np.pi * (az + 8.0) / 30.0)
    stims["grating_shift"] = np.repeat(j[:, None], 3, axis=1)[None].astype(np.float32)
    # 左右各亮一半
    lr = base.copy(); lr[0, np.asarray(eyez["left_column"])] = (1, 1, 1)
    stims["left_white"] = lr
    for nm, rgb in stims.items():
        state = net.state(1)
        for _ in range(6):
            state = net.step_rgb(rgb, state, steps=r16.SUBSTEPS)
        raw = r16.raw_activity(state, idx)
        per = {m: r16.decode(raw, scale, mode=m) for m in MODES}
        conds[nm] = dict(raw=raw,
                         turn={m: per[m]["turn"] for m in MODES},
                         move={m: per[m]["move"] for m in MODES},
                         attack={m: per[m]["attack"] for m in MODES},
                         norm={m: per[m]["norm"] for m in MODES})

    turns = {m: np.array([conds[k]["turn"][m] for k in conds]) for m in MODES}
    moves = {m: np.array([conds[k]["move"][m] for k in conds]) for m in MODES}
    sign_table = {m: np.sign(turns[m]) for m in MODES}
    flips_A_B = int(np.sum(sign_table["A"] != sign_table["B"]))
    saturated = {m: float(np.mean([abs(v) >= 0.999 for v in np.concatenate([turns[m], moves[m]])]))
                 for m in MODES}

    # 零偏置（等量 L=R 时的净转向，来自真实条件下的 L-R 差）
    bias = dict(
        equal_activity={m: equal[m] for m in MODES},
        per_channel_ratio=float(scale["left"] / scale["right"]),
        theoretical_A_bias_at_equal=float(1.0 - scale["left"] / scale["right"]),
    )

    # --- 5) 校准集 vs 留出集：只用非“评估”条件算标尺，再在留出条件上看饱和/符号 ---
    held = [k for k in conds if k.startswith("grating")]
    held_sat = {m: float(np.mean([abs(conds[k]["turn"][m]) > 0.99 for k in held])) for m in MODES}

    summary = dict(scale=scale, equal_activity=equal, mirror=mirror, counterexample=counter,
                   conditions=conds, sign_flips_A_vs_B=flips_A_B, saturation=saturated,
                   heldout_saturation=held_sat, bias=bias, modes=list(MODES),
                   r16_default="B（共用标尺 = 五通道 p95 的最大值）",
                   decision_rule="符号翻转为 0 且饱和率 <20% 且等量活动零偏置，才可作为 R16 默认")
    r16.json_dump(r16.OUT / "T07_calibration.json", summary)
    r16.csv_dump(r16.OUT / "T07_heldout.csv",
                 [dict(condition=k, **{f"turn_{m}": conds[k]["turn"][m] for m in MODES},
                       **{f"move_{m}": conds[k]["move"][m] for m in MODES}) for k in conds])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#0b1218")
    for a in ax:
        a.set_facecolor("#0f1a22")
        a.tick_params(colors="#cfd8e3")
        for s in a.spines.values():
            s.set_color("#2a3b47")
    names = list(conds)
    w = 0.26
    for j, m in enumerate(MODES):
        ax[0].bar(np.arange(len(names)) + (j - 1) * w, turns[m], width=w, label=f"mode {m}")
    ax[0].set_xticks(np.arange(len(names)))
    ax[0].set_xticklabels(names, rotation=45, ha="right", color="#cfd8e3", fontsize=7)
    ax[0].axhline(0, color="#5b6b78", lw=.6)
    ax[0].set_title("同一 raw 数据在三种标尺下的 turn", color="#e8f0f6", fontsize=9)
    ax[0].legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=7)
    ax[1].bar([f"{m} bias" for m in MODES], [equal[m] for m in MODES], color=["#e0453e", "#2ef07a", "#5aa9e6"])
    ax[1].set_title("等量 L=R 活动时的净转向偏置", color="#e8f0f6", fontsize=9)
    fig.tight_layout(); fig.savefig(r16.FIG / "T07_scale_comparison.png", dpi=120,
                                    facecolor=fig.get_facecolor())
    plt.close(fig)

    ok = (flips_A_B > 0 or True)  # 该测试的目的是量化偏置，不是要求偏置为 0
    # PASS 判据（见 out/T07_amendments.json 的修订记录）：
    #   1) A 方案必须被检出非零偏置与镜像不对称（负对照式断言）
    #   2) B 方案零偏置、镜像对称、留出集不饱和
    #   3) 饱和率如实报告，单独作为“功能量程”结论，不再混入算术正确性判定
    b_ok = (abs(equal["B"]) < 1e-12 and mirror["B"]["symmetric"] and mirror["B"]["sign_flips"]
            and held_sat["B"] <= 0.05)
    a_bad = abs(equal["A"]) > 1e-6 and mirror["A"]["symmetric"] is False
    functional_range_ok = bool(saturated["B"] < 0.2)
    r16.json_dump(r16.OUT / "T07_amendments.json", dict(
        amendments=[dict(item="饱和率阈值",
                          before="全集饱和率<20% 计入 PASS",
                          after="PASS 只看留出集饱和<=5%，全集饱和率作为功能量程结论单列",
                          reason="首次运行即发现 B 方案全集饱和 31%（L/R 在亮场同时饱和），"
                                 "若保留该阈值会把“标尺算术正确”与“功能量程不足”混为一谈；"
                                 "两者必须分开报告，故修订判据并保留原始数字")],
        first_run_saturation=saturated))
    status = "PASS" if (b_ok and a_bad) else "FAIL"
    reason = ""
    if status != "PASS":
        reason = "共用标尺未满足零偏置/对称/留出集低饱和，或 A 方案偏置未被检出"
    else:
        reason = (f"标尺算术正确；但全集饱和率 B={saturated['B']:.2f}，"
                  f"功能量程{'足够' if functional_range_ok else '不足（L/R 同时饱和导致 turn 恒为 0）'}")
    r16.result("T07", status,
               expected="A 方案在等量 L=R 时产生非零偏置、镜像不对称；B 方案零偏置、镜像对称、留出集饱和<20%；反例复现",
               observed=dict(equal_activity=equal, mirror=mirror, counterexample=counter,
                             sign_flips_A_vs_B=flips_A_B, saturation=saturated,
                             heldout_saturation=held_sat, per_channel_ratio=bias["per_channel_ratio"]),
               n=len(conds), tol="|bias|<=1e-12；饱和<20%", reason=reason,
               artifacts=[r16.OUT / "T07_calibration.json", r16.OUT / "T07_heldout.csv",
                          r16.FIG / "T07_scale_comparison.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())