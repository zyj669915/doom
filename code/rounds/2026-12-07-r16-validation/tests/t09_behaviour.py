"""T09 单侧/单细胞干预与真实位姿核对（DNa02、MDN、DNpe017、MN9）。

模型层：把指定 index 的 state 钳制在给定值（外部电流式干预），看解码输出与剂量关系。
引擎层：把解码命令送进 arena.act，实测 yaw / 前向位移是否符合命令方向。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

sys.path.insert(0, str(r16.R14))
from arena import Arena, Layout, wrap  # noqa: E402

DOSES = (0.01, 0.05, 0.1, 0.2, 0.4, 0.8)


def clamp_run(W, drive, n, cells, value, steps=6):
    h = np.zeros((n, 1))
    for _ in range(steps):
        h = 0.25 * h + 0.75 * np.tanh(W @ h + drive)
        if len(cells):
            h[cells] = value
    return h


def main():
    arr, man, meta = r16.load_source()
    directions, eyez = r16.eye_directions()
    col, _ = r16.load_columns(arr, meta)
    ref = r16.Retina(arr, meta, directions, col)
    net = r16.prod_net()
    rows_meta, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows_meta)
    scale = r16.load_scale()
    W = r16.build_W(arr)
    n = len(arr["neuron_body_id"])
    base_rgb = np.full((1, len(directions), 3), r16.NEUTRAL, np.float32)
    drive = ref.drive(base_rgb)

    rows = []
    for key in ("left", "right", "back", "forward", "attack"):
        for dose in DOSES:
            h = clamp_run(W, drive, n, idx[key], dose)
            raw = r16.raw_activity(h, idx)
            cmd = r16.decode(raw, scale, mode="B")
            rows.append(dict(channel=key, dose=dose,
                             raw_L=raw["left"], raw_R=raw["right"], raw_F=raw["forward"],
                             raw_B=raw["back"], raw_A=raw["attack"],
                             turn=cmd["turn"], move=cmd["move"], attack=cmd["attack"],
                             norm_turn=cmd["norm"]["right"] - cmd["norm"]["left"]))
    r16.csv_dump(r16.OUT / "T09_interventions.csv", rows)

    def pick(channel, field):
        return [r for r in rows if r["channel"] == channel]

    model = {}
    model["left_dose_turn"] = [(r["dose"], r["turn"]) for r in pick("left", "turn")]
    model["right_dose_turn"] = [(r["dose"], r["turn"]) for r in pick("right", "turn")]
    model["back_dose_move"] = [(r["dose"], r["move"]) for r in pick("back", "move")]
    model["forward_dose_move"] = [(r["dose"], r["move"]) for r in pick("forward", "move")]
    model["attack_dose"] = [(r["dose"], r["attack"]) for r in pick("attack", "attack")]

    mono = lambda seq, sign: all(np.sign(v) == sign and abs(v) >= abs(prev) - 1e-12
                                 for (_, prev), (_, v) in zip(seq, seq[1:])) and abs(seq[0][1]) > 0
    h_zero = clamp_run(W, drive, n, np.array([], dtype=int), 0.0)
    attack_zero_off = bool(r16.decode(r16.raw_activity(h_zero, idx), scale, mode="B")["attack"] == 0.0)
    attack_saturates = bool(all(r["attack"] == 1 for r in pick("attack", "attack")))
    checks = dict(
        left_turns_left=mono(model["left_dose_turn"], -1),
        right_turns_right=mono(model["right_dose_turn"], +1),
        back_moves_back=mono(model["back_dose_move"], -1),
        forward_moves_forward=mono(model["forward_dose_move"], +1),
        attack_zero_off=attack_zero_off,
        # 以下为“缺陷检测”项，True 表示存在缺陷
        attack_saturates_at_any_dose=attack_saturates,
    )

    # ---- 引擎层 ----
    layout = Layout(name="r16_t09", seed=91001, goal_y=0, start_y=0, start_yaw=0, target=False)
    a = Arena(layout, r16.HERE / "work_t09")
    eng = {}
    try:
        def act_measure(cmd):
            a.settle()
            p0 = a.pose()
            # arena.act 的 action[0] 正值 = 左转(yaw 增大)，与 turn(右为正) 反向
            a.act([-cmd["turn"], cmd["move"]])
            p1 = a.pose()
            heading = np.deg2rad(p0[2])
            axis = np.array([np.cos(heading), np.sin(heading)])
            d = np.array([p1[0] - p0[0], p1[1] - p0[1]])
            return dict(dyaw=float(wrap(p1[2] - p0[2])), forward=float(d @ axis),
                        requested_turn=cmd["turn"], requested_move=cmd["move"])

        # 用最大剂量对应的命令做真实执行
        for key, cmd_field in (("left", "turn"), ("right", "turn"), ("forward", "move"), ("back", "move")):
            h = clamp_run(W, drive, n, idx[key], DOSES[-1])
            cmd = r16.decode(r16.raw_activity(h, idx), scale, mode="B")
            m = act_measure(cmd)
            m["channel"] = key
            eng[key] = m
        # 后退能力：直接用引擎按钮（绕过 arena.act 的 clip）确认引擎本身支持
        a.settle()
        p0 = a.pose()
        a._pulse(forward=-20.0, tics=3)
        a.settle()
        p1 = a.pose()
        heading = np.deg2rad(p0[2])
        eng["back_raw_button"] = dict(forward=float(np.array([p1[0] - p0[0], p1[1] - p0[1]])
                                                    @ np.array([np.cos(heading), np.sin(heading)])))
    finally:
        a.close()

    eng_checks = dict(
        left_dyaw_positive=eng["left"]["dyaw"] > 1.0,
        right_dyaw_negative=eng["right"]["dyaw"] < -1.0,
        forward_moves=eng["forward"]["forward"] > 3.0,
        back_wired_in_act=eng["back"]["forward"] < -1.0,
        engine_supports_back=eng["back_raw_button"]["forward"] < -3.0,
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#0b1218")
    for x in ax:
        x.set_facecolor("#0f1a22"); x.tick_params(colors="#cfd8e3")
        for s in x.spines.values():
            s.set_color("#2a3b47")
    for key, style in (("left", "o-"), ("right", "s-")):
        d = model[f"{key}_dose_turn"]
        ax[0].plot([x for x, _ in d], [y for _, y in d], style, label=key)
    ax[0].axhline(0, color="#5b6b78", lw=.6)
    ax[0].set_title("DNa02 单侧钳制 → turn", color="#e8f0f6", fontsize=9)
    ax[0].legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=8)
    for key in ("forward", "back"):
        d = model[f"{key}_dose_move"]
        ax[1].plot([x for x, _ in d], [y for _, y in d], "o-", label=key)
    ax[1].axhline(0, color="#5b6b78", lw=.6)
    ax[1].set_title("DNpe017 / MDN 钳制 → move", color="#e8f0f6", fontsize=9)
    ax[1].legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=8)
    fig.tight_layout(); fig.savefig(r16.FIG / "T09_dose.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    r16.json_dump(r16.OUT / "T09_summary.json", dict(model=model, checks=checks,
                                                     engine=eng, engine_checks=eng_checks,
                                                     doses=list(DOSES)))
    bad = [k for k, v in checks.items() if k != "attack_saturates_at_any_dose" and not v]
    bad += [k for k, v in eng_checks.items() if not v]
    if checks["attack_saturates_at_any_dose"]:
        bad.append("attack_saturates_at_any_dose")
    status = "PASS" if not bad else "FAIL"
    reason = "" if not bad else "未通过: " + ",".join(bad)
    r16.result("T09", status,
               expected="单侧 DNa02 剂量单调同侧转向；MDN 钳制产生后退且引擎执行倒退；DNpe017 为 BCI 前进通道；MN9 为阈值化开火（非天然攻击）；"
                        "真实位姿方向与命令一致",
               observed=dict(checks=checks, engine_checks=eng_checks, engine=eng,
                             back_note="arena.act 把 action[1] clip 到 [0,1]，后退无法通过生产接口执行"),
               n=len(rows), tol="方向单调、|Δyaw|>1°、位移>3", reason=reason,
               artifacts=[r16.OUT / "T09_interventions.csv", r16.OUT / "T09_summary.json",
                          r16.FIG / "T09_dose.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())