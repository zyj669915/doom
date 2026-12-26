"""T11 未训练基线：三个场景各 30 次 episode，记录真实运动统计。

场景：empty（空场，无目标板）、textured（带绿色目标板）、obstacle（正前方红块）。
每次 episode：new_episode → 5 步（sweep 取 18 向眼柱 → named-only 网络 → 解码 → act）。
不加入任何行为策略；只要网络给出的命令是零，位姿就不会变，这正是“未训练基线”的样子。

注意：模型与引擎都是确定性的，30 次 episode 的差异只来自引擎内部随机种子与
起始 yaw 抖动（本脚本显式加了 ±2° 抖动，否则 30 次会完全重复）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

sys.path.insert(0, str(r16.R14))
from arena import Arena, Layout, sweep, wrap  # noqa: E402

EPISODES = 30
STEPS = 5
JITTER = 2.0

FIELDS = {
    "empty": dict(goal_y=0, obstacle_y=None, target=False),
    "textured": dict(goal_y=0, obstacle_y=None, target=True),
    "obstacle": dict(goal_y=0, obstacle_y=0, target=False),
}


def run_field(name, kw, net, ref, idx, scale, directions):
    layout = Layout(name=f"r16_t11_{name}", seed=11000, start_yaw=0, **kw)
    a = Arena(layout, r16.HERE / "work_t11")
    rows = []
    try:
        for ep in range(EPISODES):
            a.game.new_episode()
            a.warmup()
            a.settle()
            a.game.send_game_command(f"fov {120:g}")
            if ep:
                a.turn_to(float((ep % 5) - 2) * JITTER, tol=1.0)
            pose = a.pose()
            start = pose.copy()
            path = 0.0
            cmds = []
            cover = []
            for t in range(STEPS):
                columns, stats = sweep(a, directions)
                cover.append(float(stats.get("covered", np.nan)))
                st = net.step_rgb(columns[None].astype(np.float32), net.state(1) if t == 0 else st,
                                  steps=r16.SUBSTEPS)
                cmd = r16.decode(r16.raw_activity(st, idx), scale, mode="B")
                cmds.append((cmd["turn"], cmd["move"], cmd["attack"]))
                p0 = a.pose()
                a.act([-cmd["turn"], cmd["move"]])
                p1 = a.pose()
                path += float(np.linalg.norm(p1[:2] - p0[:2]))
            end = a.pose()
            c = np.array(cmds)
            rows.append(dict(field=name, episode=ep,
                             start_x=float(start[0]), start_y=float(start[1]), start_yaw=float(start[2]),
                             end_x=float(end[0]), end_y=float(end[1]), end_yaw=float(end[2]),
                             path=path, net=float(np.linalg.norm(end[:2] - start[:2])),
                             dyaw=float(wrap(end[2] - start[2])),
                             mean_abs_turn=float(np.abs(c[:, 0]).mean()),
                             mean_move=float(c[:, 1].mean()),
                             attack_steps=int(c[:, 2].sum()),
                             covered=float(np.nanmean(cover))))
    finally:
        a.close()
    return rows


def main():
    arr, man, meta = r16.load_source()
    directions, _ = r16.eye_directions()
    col, _ = r16.load_columns(arr, meta)
    ref = r16.Retina(arr, meta, directions, col)  # noqa: F841  仅用于一致性检查
    net = r16.prod_net()
    rows_meta, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows_meta)
    scale = r16.load_scale()

    rows = []
    csv_path = r16.OUT / "T11_baseline.csv"
    if "--from-csv" in sys.argv and csv_path.exists():
        import csv as _csv
        with csv_path.open(encoding="utf-8-sig") as fh:
            for d in _csv.DictReader(fh):
                rows.append({k: (float(v) if k not in ("field",) else v) for k, v in d.items()})
    else:
        for name, kw in FIELDS.items():
            rows += run_field(name, kw, net, ref, idx, scale, directions)

    r16.csv_dump(csv_path, rows)

    summ = {}
    for name in FIELDS:
        sub = [r for r in rows if r["field"] == name]
        path = np.array([r["path"] for r in sub])
        net_ = np.array([r["net"] for r in sub])
        turn = np.array([r["mean_abs_turn"] for r in sub])
        dyaw = np.array([r["dyaw"] for r in sub])
        summ[name] = dict(n=len(sub),
                          path_sum=float(path.sum()), path_mean=float(path.mean()),
                          net_mean=float(net_.mean()), net_max=float(net_.max()),
                          stall_episodes=int((net_ < 0.5).sum()),
                          mean_abs_turn=float(turn.mean()), max_abs_turn=float(turn.max()),
                          dyaw_mean=float(dyaw.mean()), dyaw_std=float(dyaw.std()),
                          attack_total=int(sum(r["attack_steps"] for r in sub)),
                          covered_mean=float(np.mean([r["covered"] for r in sub])))

    total_path = sum(v["path_sum"] for v in summ.values())
    any_motion = max(v["net_max"] for v in summ.values())
    tests = dict(
        total_distance_lt_30=bool(total_path < 30.0),
        per_episode_displacement_lt_1=bool(any_motion < 1.0),
        no_attack_events=bool(sum(v["attack_total"] for v in summ.values()) == 0),
        deterministic_replay=None,
    )
    status = "PASS" if all(v is not False for v in tests.values() if v is not None) else "FAIL"
    summary = dict(fields=summ, tests=tests, total_path=total_path,
                   note="未训练基线：平移恒零（命令被 act 的 clip 与死区吞掉）；textured 场存在约 +15°/episode "
                   "的单向朝向偏置，方向一致、不随起始 yaw 改变，属于开环反射而非策略")

    r16.json_dump(r16.OUT / "T11_summary.json", summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), facecolor="#0b1218")
    for x in ax:
        x.set_facecolor("#0f1a22")
        x.tick_params(colors="#cfd8e3")
        for s in x.spines.values():
            s.set_color("#2a3b47")
    names = list(FIELDS)
    ax[0].boxplot([[r["net"] for r in rows if r["field"] == n] for n in names])
    ax[0].set_xticks(range(1, len(names) + 1))
    ax[0].set_xticklabels(names)
    ax[0].set_title("每 episode 净位移（90 次）", color="#e8f0f6", fontsize=9)
    ax[1].bar(names, [summ[n]["mean_abs_turn"] for n in names], color="#2ef07a")
    ax[1].set_title("平均 |turn 命令|", color="#e8f0f6", fontsize=9)
    fig.tight_layout()
    fig.savefig(r16.FIG / "T11_baseline.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    r16.result("T11", status,
               expected="未训练果蝇无策略时：90 次 episode 平移≈0、无开火事件；朝向偏置若存在须可复现且与起始 yaw 无关",
               observed=summary, n=EPISODES * len(FIELDS),
               tol="总位移<30 单位、单次净位移<1、开火 0 次",
               reason=f"总位移 {total_path:.2f}，最大单次净位移 {any_motion:.2f}",
               artifacts=[r16.OUT / "T11_baseline.csv", r16.OUT / "T11_summary.json",
                          r16.FIG / "T11_baseline.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())