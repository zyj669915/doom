"""T08 视动反应（open-loop）：水平移动条纹 → DNa02 左右差 → turn。

预注册（运行前固定）：
  az = atan2(y, x)：az=0 正前，az=+90° 左侧；
  I(az,t) = 0.5 + 0.4 sin(2π az/λ − 2π v t/λ + φ)，v 为每更新步角位移（deg/step）；
  v>0 = 条纹向 +az（左）移动 → 跟随转向预期 turn=R−L<0；v<0 → turn>0。
  每条件 30 个独立相位；基线 20 步 / 刺激 60 步 / 恢复 20 步。

内存策略：只保留每步的 30 维指标，不保存 166700×30 的状态，避免 OOM。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

LAMBDA = 30.0
BASE_STEPS, STIM_STEPS, REC_STEPS = 20, 60, 20
DT_SCENE = 0.2
SPEEDS = {"left_v30": 30.0, "right_v30": -30.0, "left_v120": 120.0, "right_v120": -120.0}
N_TRIAL = 30


def grating(az, phases, shift):
    i = 0.5 + 0.4 * np.sin(2 * np.pi * az[None, :] / LAMBDA + shift + np.asarray(phases)[:, None])
    return np.repeat(i[:, :, None], 3, axis=2).astype(np.float32)


def main():
    arr, man, meta = r16.load_source()
    directions, eyez = r16.eye_directions()
    az = r16.azimuth_deg(directions)
    col, _ = r16.load_columns(arr, meta)
    net = r16.prod_net()
    rows_meta, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows_meta)
    scale = r16.load_scale()
    sc = scale["common"]

    rng = np.random.default_rng(8107)
    phases = rng.uniform(0, 2 * np.pi, N_TRIAL)
    neutral = np.full((N_TRIAL, len(directions), 3), r16.NEUTRAL, np.float32)

    def turn_of(state):
        L = state[idx["left"]].mean(0) / sc
        R = state[idx["right"]].mean(0) / sc
        return np.clip(R, 0, 1) - np.clip(L, 0, 1)

    results, traces = {}, {}
    for name, v_deg_s in SPEEDS.items():
        v_step = v_deg_s * DT_SCENE
        state = net.state(N_TRIAL)
        turns, rawL, rawR = [], [], []
        static = grating(az, phases, 0.0)
        for t in range(BASE_STEPS):
            state = net.step_rgb(static, state, steps=r16.SUBSTEPS)
            turns.append(turn_of(state)); rawL.append(state[idx["left"]].mean(0)); rawR.append(state[idx["right"]].mean(0))
        for t in range(STIM_STEPS):
            rgb = grating(az, phases, -np.deg2rad(v_step) * 0 + (2 * np.pi * (-v_step) * t / LAMBDA))
            state = net.step_rgb(rgb, state, steps=r16.SUBSTEPS)
            turns.append(turn_of(state)); rawL.append(state[idx["left"]].mean(0)); rawR.append(state[idx["right"]].mean(0))
        for t in range(REC_STEPS):
            state = net.step_rgb(neutral, state, steps=r16.SUBSTEPS)
            turns.append(turn_of(state)); rawL.append(state[idx["left"]].mean(0)); rawR.append(state[idx["right"]].mean(0))

        turns = np.array(turns); rawL = np.array(rawL); rawR = np.array(rawR)
        b = turns[:BASE_STEPS].mean(0)
        stim = turns[BASE_STEPS:BASE_STEPS + STIM_STEPS]
        rec = stim.mean(0)            # 每 trial 的刺激窗均值
        diff = rawR - rawL
        d_stim = diff[BASE_STEPS:BASE_STEPS + STIM_STEPS].mean(0)
        rec_row = dict(
            condition=name, v_deg_per_s=v_deg_s, v_deg_per_step=float(v_step), trials=N_TRIAL,
            base_turn=float(b.mean()),
            stim_turn_mean=float(rec.mean()),
            delta_turn_mean=float((rec - b).mean()),
            delta_turn_ci95=float(1.96 * (rec - b).std(ddof=1) / np.sqrt(N_TRIAL)),
            raw_R_minus_L_mean=float(d_stim.mean()),
            raw_R_minus_L_ci95=float(1.96 * d_stim.std(ddof=1) / np.sqrt(N_TRIAL)),
            raw_left_mean=float(rawL[BASE_STEPS:BASE_STEPS + STIM_STEPS].mean()),
            raw_right_mean=float(rawR[BASE_STEPS:BASE_STEPS + STIM_STEPS].mean()),
            frac_saturated=float(np.mean(np.abs(stim) >= 0.999)),
            stim_turn_std=float(stim.std(0).mean()),
        )
        sign = -1 if v_deg_s > 0 else +1
        rec_row["correct_frac_turn"] = float(np.mean(np.sign(rec - b) == sign))
        rec_row["correct_frac_raw"] = float(np.mean(np.sign(d_stim) == sign))
        results[name] = rec_row
        traces[name] = dict(turn=turns[:, 0] - b[0], rawdiff=diff.mean(1))

    # 静止组（同样 80 步，不移动）
    state = net.state(N_TRIAL)
    for _ in range(BASE_STEPS + STIM_STEPS):
        state = net.step_rgb(static, state, steps=r16.SUBSTEPS)
    st = turn_of(state)
    results["static"] = dict(condition="static", v_deg_per_s=0.0, trials=N_TRIAL,
                             delta_turn_mean=float(st.mean()),
                             delta_turn_ci95=float(1.96 * st.std(ddof=1) / np.sqrt(N_TRIAL)),
                             frac_saturated=float(np.mean(np.abs(st) >= 0.999)))

    r16.csv_dump(r16.OUT / "T08_okr.csv", list(results.values()))
    r16.json_dump(r16.OUT / "T08_summary.json", results)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#0b1218")
    for a in ax:
        a.set_facecolor("#0f1a22"); a.tick_params(colors="#cfd8e3")
        for s in a.spines.values():
            s.set_color("#2a3b47")
    for name, tr in traces.items():
        ax[0].plot(tr["turn"], label=name)
        ax[1].plot(tr["rawdiff"], label=name)
    ax[0].axvline(BASE_STEPS, color="#5b6b78", ls="--", lw=.6)
    ax[1].axvline(BASE_STEPS, color="#5b6b78", ls="--", lw=.6)
    ax[0].set_title("turn 时间曲线（虚线=刺激开始）", color="#e8f0f6", fontsize=9)
    ax[1].set_title("DNa02 raw R−L", color="#e8f0f6", fontsize=9)
    ax[0].legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=7)
    fig.tight_layout(); fig.savefig(r16.FIG / "T08_okr.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    acc_turn = float(np.mean([results[k]["correct_frac_turn"] for k in SPEEDS]))
    acc_raw = float(np.mean([results[k]["correct_frac_raw"] for k in SPEEDS]))
    static_ok = abs(results["static"]["delta_turn_mean"]) < 0.05
    ok = acc_turn >= 0.9 and static_ok
    status = "PASS" if ok else "FAIL"
    reason = ("turn 方向正确率 %.2f（目标≥0.90）；raw DNa02 符号正确率 %.2f；"
              "静止组 turn=%.3f；饱和比例均值 %.2f"
              % (acc_turn, acc_raw, results["static"]["delta_turn_mean"],
                 np.mean([results[k]["frac_saturated"] for k in SPEEDS])))
    r16.result("T08", status,
               expected="左右各 30 相位：turn 方向正确率≥0.90；静止组无明显诱发转向",
               observed=dict(accuracy_turn=acc_turn, accuracy_raw=acc_raw, per_condition=results),
               n=int(4 * N_TRIAL), tol="方向正确率≥0.90", reason=reason,
               artifacts=[r16.OUT / "T08_okr.csv", r16.FIG / "T08_okr.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())