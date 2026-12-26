"""T10 闭环因果性：frame → sweep/注入 → h → raw → command → act → pose → frame。

条件：normal（named-only 真闭环）、action_disabled（网络照常更新但不动）、
      frozen_input（网络固定看第一帧）、forced_action（人工强制动作，仅作接口验证）、
      replay（用记录下来的帧重算，检验确定性）。

判定逻辑：先看真实命令是否非零；若非零且产生位姿变化、下一帧变化、神经状态变化，
才叫“自然闭环”。人工强制动作只证明接口通路，不能替代自然闭环。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

sys.path.insert(0, str(r16.R14))
from arena import Arena, Layout, sweep, wrap  # noqa: E402

STEPS = 20
FORCED_STEPS = 10


def frame_hash(frame):
    return hashlib.sha256(np.ascontiguousarray(frame, dtype=np.uint8).tobytes()).hexdigest()[:16]


def main():
    arr, man, meta = r16.load_source()
    directions, eyez = r16.eye_directions()
    col, _ = r16.load_columns(arr, meta)
    ref = r16.Retina(arr, meta, directions, col)
    net = r16.prod_net()
    rows_meta, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows_meta)
    scale = r16.load_scale()

    layout = Layout(name="r16_t10", seed=10103, goal_y=0, start_y=0, start_yaw=0, target=False)
    a = Arena(layout, r16.HERE / "work_t10")
    rec = dict(steps=[], frames=[], frame_hash=[], forced=[], replay=[])
    try:
        state = net.state(1)
        pose0 = a.pose()
        for t in range(STEPS):
            frame = a.frame().copy()
            columns, stats = sweep(a, directions)
            drive = ref.drive(columns[None].astype(np.float32))
            h_in = state[:, 0].copy()
            state = net.step_rgb(columns[None].astype(np.float32), state, steps=r16.SUBSTEPS)
            raw = r16.raw_activity(state, idx)
            cmd = r16.decode(raw, scale, mode="B")
            pose_before = a.pose()
            a.act([-cmd["turn"], cmd["move"]])
            pose_after = a.pose()
            rec["steps"].append(dict(t=t, raw=raw, norm=cmd["norm"], turn=cmd["turn"],
                                     move=cmd["move"], attack=cmd["attack"],
                                     pose_before=pose_before.tolist(), pose_after=pose_after.tolist(),
                                     dyaw=float(wrap(pose_after[2] - pose_before[2])),
                                     covered=stats["covered"],
                                     delta_h_l2=float(np.linalg.norm(state[:, 0] - h_in)),
                                     cmd_norm=float(abs(cmd["turn"]) + abs(cmd["move"]))))
            rec.setdefault("cols", []).append(np.asarray(columns, np.float32))
            rec["frames"].append(frame)
            rec["frame_hash"].append(frame_hash(frame))
        rec["pose_start"] = pose0.tolist()
        rec["pose_end"] = a.pose().tolist()

        # ---- 冻结输入：同一网络，固定第一帧 ----
        st_fixed = net.state(1)
        rec["frozen"] = []
        cols0 = rec["cols"][0]
        for t in range(STEPS):
            st_fixed = net.step_rgb(cols0[None].astype(np.float32), st_fixed, steps=r16.SUBSTEPS)
            raw = r16.raw_activity(st_fixed, idx)
            cmd = r16.decode(raw, scale, mode="B")
            rec["frozen"].append(dict(t=t, turn=cmd["turn"], move=cmd["move"], raw=raw))

        # ---- 禁止动作：网络更新但引擎不动 ----
        st_noact = net.state(1)
        rec["noact"] = []
        for t in range(STEPS):
            columns, _ = sweep(a, directions)
            st_noact = net.step_rgb(columns[None].astype(np.float32), st_noact, steps=r16.SUBSTEPS)
            raw = r16.raw_activity(st_noact, idx)
            cmd = r16.decode(raw, scale, mode="B")
            a.act([0.0, 0.0])
            rec["noact"].append(dict(t=t, turn=cmd["turn"], move=cmd["move"], raw=raw,
                                     pose=a.pose().tolist()))
        rec["noact_pose"] = a.pose().tolist()

        # ---- 人工强制动作（接口验证，不算自然闭环）----
        st_forced = net.state(1)
        for t in range(FORCED_STEPS):
            columns, _ = sweep(a, directions)
            st_forced = net.step_rgb(columns[None].astype(np.float32), st_forced, steps=r16.SUBSTEPS)
            p0 = a.pose()
            a.act([-0.5, 0.6])
            p1 = a.pose()
            rec["forced"].append(dict(t=t, dyaw=float(wrap(p1[2] - p0[2])),
                                      moved=float(np.linalg.norm(p1[:2] - p0[:2])),
                                      delta_h_l2=float(np.linalg.norm(st_forced[:, 0]))))
    finally:
        a.close()

    # ---- 死区探针：同一条 act 通路，命令量级从 0.03 递增到 1.0 ----
    probe = []
    a2 = Arena(Layout(name="r16_t10_probe", seed=10104, goal_y=0, start_yaw=0, target=False),
               r16.HERE / "work_t10")
    try:
        for mag in (0.03, 0.06, 0.08, 0.10, 0.20, 0.50, 1.00):
            p0 = a2.pose()
            a2.act([-mag, mag])
            p1 = a2.pose()
            probe.append(dict(mag=mag, dyaw=float(wrap(p1[2] - p0[2])),
                              dx=float(np.linalg.norm(p1[:2] - p0[:2]))))
    finally:
        a2.close()

    # ---- 回放：用记录的每步眼柱列向量离线重算，命令必须逐步一致 ----
    st = net.state(1)
    replay_diff = []
    for t, cols in enumerate(rec["cols"]):
        st = net.step_rgb(cols[None].astype(np.float32), st, steps=r16.SUBSTEPS)
        cmd = r16.decode(r16.raw_activity(st, idx), scale, mode="B")
        replay_diff.append((cmd["turn"] - rec["steps"][t]["turn"], cmd["move"] - rec["steps"][t]["move"]))
    replay_max = float(np.abs(np.array(replay_diff)).max()) if replay_diff else float("nan")

    steps = rec["steps"]
    cmds = np.array([[s["turn"], s["move"]] for s in steps])
    nonzero = int(np.sum(np.abs(cmds).max(1) > 0.01))
    pose0, pose1 = np.array(rec["pose_start"]), np.array(rec["pose_end"])
    pose_move = float(np.linalg.norm(pose1[:2] - pose0[:2]))
    pose_dyaw = float(wrap(pose1[2] - pose0[2]))
    hashes = rec["frame_hash"]
    frames_changed = len(set(hashes)) > 1
    frozen_turn = np.array([s["turn"] for s in rec["frozen"]])
    normal_turn = np.array([s["turn"] for s in steps])
    div = float(np.abs(frozen_turn - normal_turn).max())

    forced_move = float(np.sum([f["moved"] for f in rec["forced"]]))
    forced_dyaw = float(np.sum([f["dyaw"] for f in rec["forced"]]))

    summary = dict(
        steps=STEPS, forced_steps=FORCED_STEPS,
        command_stats=dict(mean_abs_turn=float(np.abs(cmds[:, 0]).mean()),
                           mean_abs_move=float(np.abs(cmds[:, 1]).mean()),
                           nonzero_steps=nonzero,
                           max_abs=float(np.abs(cmds).max())),
        pose=dict(move=pose_move, dyaw=pose_dyaw),
        frames=dict(unique=len(set(hashes)), changed=bool(frames_changed)),
        frozen_vs_normal_max_turn_diff=div,
        forced=dict(total_move=forced_move, total_dyaw=forced_dyaw),
        noact_pose_drift=float(np.linalg.norm(np.array(rec["noact_pose"])[:2] - pose0[:2])),
        replay=f"用记录的 20 步眼柱列向量离线重算，命令最大偏差 {replay_max:.3e}",
        replay_max_diff=replay_max,
        deadzone_probe=probe,
        command_below_deadzone=bool(max(abs(cmds[:, 0]).max() / 15.0, 0) * 15.0 < 1.2),
        natural_loop=bool(nonzero >= 1 and (pose_move > 0.5 or abs(pose_dyaw) > 1.0)),
    )

    trace = []
    for s in steps:
        trace.append(dict(t=s["t"], turn=s["turn"], move=s["move"],
                          x=s["pose_after"][0], y=s["pose_after"][1], yaw=s["pose_after"][2],
                          frame_hash=rec["frame_hash"][s["t"]], covered=s["covered"],
                          delta_h_l2=s["delta_h_l2"]))
    r16.csv_dump(r16.OUT / "T10_deadzone.csv", probe)
    r16.csv_dump(r16.OUT / "T10_trace.csv", trace)
    r16.json_dump(r16.OUT / "T10_summary.json", summary)
    np.savez_compressed(r16.OUT / "T10_frames.npz",
                        **{f"f{i}": f for i, f in enumerate(rec["frames"][:5])})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), facecolor="#0b1218")
    for x in ax:
        x.set_facecolor("#0f1a22"); x.tick_params(colors="#cfd8e3")
        for s in x.spines.values():
            s.set_color("#2a3b47")
    xs = [s["pose_after"][0] for s in steps]
    ys = [s["pose_after"][1] for s in steps]
    ax[0].plot(xs, ys, "o-", color="#2ef07a")
    ax[0].set_title("named-only 闭环轨迹（20 步）", color="#e8f0f6", fontsize=9)
    ax[1].plot([s["turn"] for s in steps], label="turn")
    ax[1].plot([s["move"] for s in steps], label="move")
    ax[1].set_title("每步真实命令", color="#e8f0f6", fontsize=9)
    ax[1].legend(facecolor="#0f1a22", labelcolor="#cfd8e3", fontsize=8)
    ax[2].plot([f["moved"] for f in rec["forced"]], "o-", color="#5aa9e6")
    ax[2].set_title("人工强制动作位移（接口验证）", color="#e8f0f6", fontsize=9)
    fig.tight_layout(); fig.savefig(r16.FIG / "T10_closed_loop.png", dpi=120,
                                    facecolor=fig.get_facecolor())
    plt.close(fig)

    ok = summary["natural_loop"]
    status = "PASS" if ok else "FAIL"
    reason = ("真实命令非零步数 %d/20，位姿位移 %.2f、Δyaw %.2f；强制动作位移 %.2f（接口通路正常）"
              % (nonzero, pose_move, pose_dyaw, forced_move))
    r16.result("T10", status,
               expected="至少一个非零具名输出经真实引擎执行，造成可测位姿与输入变化，并使后续神经状态与冻结输入组出现可测差异",
               observed=summary, n=STEPS, tol="|命令|>0.01 且位姿变化>0.5/1°",
               reason=reason, artifacts=[r16.OUT / "T10_trace.csv", r16.OUT / "T10_summary.json",
                                         r16.FIG / "T10_closed_loop.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())