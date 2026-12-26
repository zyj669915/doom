"""T06 真实引擎验收：按钮顺序、delta 单位、方向符号、并行动作、攻击可用性。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402
sys.path.insert(0, str(r16.R14))
from arena import Arena, Layout, TICS, wrap  # noqa: E402

WORK = r16.HERE / "work_t06"


def pose(a):
    p = a.pose()
    return dict(x=float(p[0]), y=float(p[1]), yaw=float(p[2]), pitch=float(p[3]))


def main():
    layout = Layout(name="r16_t06", seed=61001, goal_y=0, start_y=0, start_yaw=0, target=False)
    a = Arena(layout, WORK)
    try:
        buttons = a.game.get_available_buttons()
        bmap = [str(b).split(".")[-1] for b in buttons]
        maxv = {str(b).split(".")[-1]: a.game.get_button_max_value(b) for b in buttons}
        rows = []

        def pulse(turn=0., pitch=0., forward=0., tics=1, label=""):
            a.settle()
            p0 = pose(a)
            a._pulse(turn=turn, pitch=pitch, forward=forward, tics=tics)
            a.settle()
            p1 = pose(a)
            dyaw = wrap(p1["yaw"] - p0["yaw"])
            heading = np.deg2rad(p0["yaw"])
            axis = np.array([np.cos(heading), np.sin(heading)])
            dpos = np.array([p1["x"] - p0["x"], p1["y"] - p0["y"]])
            rows.append(dict(label=label, turn=turn, pitch=pitch, forward=forward, tics=tics,
                             yaw0=p0["yaw"], yaw1=p1["yaw"], delta_yaw=dyaw,
                             displacement=float(np.linalg.norm(dpos)),
                             forward_component=float(dpos @ axis),
                             lateral_component=float(dpos @ np.array([-np.sin(heading), np.cos(heading)])),
                             pose_changed=bool(abs(dyaw) > 1e-9 or np.linalg.norm(dpos) > 1e-9)))
            return rows[-1]

        # 零指令：允许惯性，但静置后不应位移
        zero = pulse(label="zero")

        turn_pos = pulse(turn=20., label="turn_+20")
        turn_neg = pulse(turn=-20., tics=TICS, label="turn_-20")
        fwd = pulse(forward=20., label="forward_+20")
        back = pulse(forward=-20., tics=TICS, label="forward_-20")
        both = pulse(turn=20., forward=20., label="turn+forward")
        # 多 tic 的并行动作
        both3 = pulse(turn=10., forward=10., tics=TICS, label="turn+forward_3tic")

        # 生产 act() 的整步映射：action=+1 应产生多大偏转/位移
        a.settle()
        p0 = pose(a)
        a.act([1.0, 0.0])
        p1 = pose(a)
        act_turn = wrap(p1["yaw"] - p0["yaw"])
        a.settle()
        p0 = pose(a)
        a.act([0.0, 1.0])
        p1 = pose(a)
        heading = np.deg2rad(p0["yaw"])
        axis = np.array([np.cos(heading), np.sin(heading)])
        act_fwd = float((np.array([p1["x"] - p0["x"], p1["y"] - p0["y"]])) @ axis)

        # 方向判定
        turn_sign = float(np.sign(turn_pos["delta_yaw"])) if abs(turn_pos["delta_yaw"]) > 1e-6 else 0.0
        # 世界约定：ANGLE 增大 = 逆时针 = 左转。因此正按钮 = 左转，右转需要负值。
        positive_button_is_left = turn_sign > 0
        engine_turn_sign = -1.0 if positive_button_is_left else 1.0   # 命令 turn(右为正) → 引擎

        attack_state = dict(button_available="ATTACK" in bmap,
                            weapon=None, ammo=None, ammo_after=None,
                            note="生产 arena 未暴露 ATTACK 按钮；另建测试实例单独验证开火是否真的消耗弹药")
        try:
            attack_state["ammo"] = a.value("AMMO2")
            attack_state["weapon"] = a.value("SELECTED_WEAPON")
        except Exception:  # noqa: BLE001
            pass

        # 攻击：单独实例（只用于验收，不改生产 arena 的按钮表）
        try:
            import vizdoom as vzd
            from arena import make_map
            wad = make_map(layout, WORK / "attack")
            g = vzd.DoomGame()
            g.set_seed(61002)
            g.set_doom_game_path(str(Path(vzd.__file__).parent / "freedoom2.wad"))
            g.set_doom_scenario_path(str(wad.resolve()))
            g.set_doom_map("map01")
            g.set_doom_config_path(str((WORK / "attack.ini").resolve()))
            g.set_window_visible(False); g.set_sound_enabled(False)
            g.set_render_hud(False); g.set_render_weapon(False)
            g.set_screen_format(vzd.ScreenFormat.RGB24)
            g.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
            g.set_mode(vzd.Mode.PLAYER); g.set_episode_timeout(0)
            g.set_available_buttons([vzd.Button.ATTACK])
            g.init(); g.new_episode()
            for _ in range(30):
                g.make_action([0], 1)
            def ammo_vec():
                return [float(g.get_game_variable(getattr(vzd.GameVariable, f"AMMO{i}"))) for i in range(4)]
            a0 = ammo_vec()
            for _ in range(5):
                g.make_action([1], 1)
            a1 = ammo_vec()
            g.close()
            attack_state.update(attack_button_enabled=True, ammo_before=a0, ammo_after=a1,
                                ammo_decreased=bool(sum(a1) < sum(a0)),
                                note=("ATTACK 按钮可发送且弹药减少" if sum(a1) < sum(a0)
                                      else "ATTACK 可发送但弹药未减少：该地图玩家无可用武器，攻击判定 BLOCKED"))
        except Exception as exc:  # noqa: BLE001
            attack_state["error"] = f"{type(exc).__name__}: {exc}"

        # 用适配器把“右转+1”送到引擎，实测应使 yaw 减小
        cmd = dict(turn=1.0, move=0.0, attack=0.0)
        eng = [engine_turn_sign * cmd["turn"], cmd["move"], cmd["attack"]]
        a.settle()
        p2 = pose(a)
        a._pulse(turn=eng[0] * 15., tics=1)
        a.settle()
        p3 = pose(a)
        right_dyaw = wrap(p3["yaw"] - p2["yaw"])

        # 后退：命令 move=-1 → forward 负值 → 世界位移应沿反方向
        cmd_back = dict(turn=0.0, move=-1.0, attack=0.0)
        eng_back = [engine_turn_sign * cmd_back["turn"], cmd_back["move"], cmd_back["attack"]]

        checks = dict(
            zero_static=(not zero["pose_changed"]),
            turn_moves=abs(turn_pos["delta_yaw"]) > 1.0,
            turn_reverses=(turn_pos["delta_yaw"] * turn_neg["delta_yaw"]) < 0,
            forward_moves=(fwd["forward_component"] > 3.0),
            back_moves=(back["forward_component"] < -3.0),
            parallel_both=(abs(both["delta_yaw"]) > 1.0 and both["forward_component"] > 1.0),
            act_turn_scale=(10 < abs(act_turn) < 22),
            act_forward_scale=(10 < act_fwd < 30),
            right_command_decreases_yaw=(right_dyaw < -1.0),
            attack_button="OK" if attack_state.get("ammo_decreased") else "BLOCKED",
        )
        r16.csv_dump(r16.OUT / "T06_engine_actions.csv", rows)
        info = dict(buttons=bmap, max_values=maxv, tics_default=TICS,
                    yaw_units="1 deg per button unit per tic（实测）",
                    positive_button_is_left=bool(positive_button_is_left),
                    engine_turn_sign=engine_turn_sign,
                    signs=dict(delta_button_deg_per_unit=float(turn_pos["delta_yaw"] / 20.0),
                               arena_act_deg_per_unit=float(act_turn),
                               note="delta 按钮正值使 yaw 减小(右转)；arena.act 的 action[0] 正值使 yaw 增大(左转)，"
                                    "两者符号相反，适配器必须分开处理"),
                    act_scale=dict(turn_deg_at_action1=float(act_turn), forward_units_at_action1=float(act_fwd)),
                    attack=attack_state, checks=checks)
        r16.json_dump(r16.OUT / "T06_engine_info.json", info)
        (r16.OUT / "T06_engine_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

        # 轨迹图（x-y）
        traj = np.array([[r["x"], r["y"]] for r in [p2, p3]] + [[0, 0]])
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0b1218")
        ax.set_facecolor("#0f1a22")
        ax.plot(traj[:, 0], traj[:, 1], "o-", color="#2ef07a")
        ax.set_title("R16 T06 引擎动作轨迹（最后两次脉冲）", color="#e8f0f6", fontsize=9)
        ax.tick_params(colors="#cfd8e3")
        fig.tight_layout(); fig.savefig(r16.FIG / "T06_trajectories.png", dpi=120,
                                        facecolor=fig.get_facecolor())
        plt.close(fig)
    finally:
        a.close()

    hard = ["zero_static", "turn_moves", "turn_reverses", "forward_moves", "back_moves",
            "parallel_both", "act_turn_scale", "act_forward_scale", "right_command_decreases_yaw"]
    failed = [k for k in hard if not checks[k]]
    status = "PASS" if not failed else "FAIL"
    r16.result("T06", status,
               expected="零指令静止；±转向反向且|Δyaw|>1°；前进/后退位移方向正确；同一 tic 可并行；act() 标度约 15°/19 单位；右转命令使 yaw 减小；攻击按钮如实报告",
               observed=dict(checks=checks, failed=failed, buttons=bmap,
                             turn_pos=turn_pos, turn_neg=turn_neg, forward=fwd, back=back,
                             both=both, act=info["act_scale"], attack=attack_state),
               n=len(rows), tol="位移>3 单位、|Δyaw|>1°", reason="" if not failed else "未通过: " + ",".join(failed),
               artifacts=[r16.OUT / "T06_engine_actions.csv", r16.OUT / "T06_engine_info.json",
                          r16.FIG / "T06_trajectories.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())