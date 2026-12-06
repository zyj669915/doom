"""ViZDoom 全景覆盖测试：只用转向/俯仰扫描，检查 1771 个眼柱是否全部拿到射线。

不改动 arena.py，独立验证引擎侧是否支持 R14 设计的 18 视角扫描。
"""
import os, sys, math, json
from pathlib import Path
import numpy as np
import vizdoom as vzd

R14 = Path(r"D:\doom\code\rounds\2026-12-06-doom-vision-r14")
sys.path.insert(0, str(R14))
from arena import Layout, make_map, project_views, wrap
from colour_controller import DEFAULT_ROOT
from controller import eye_directions

TICS = 3
PITCHES = [0.0, 45.0, -28.0]      # 引擎实测可动范围 -32..+56
AZIMUTHS = [0, 60, 120, 180, 240, 300]


def build(layout, where):
    where.mkdir(parents=True, exist_ok=True)
    wad = make_map(layout, where)
    g = vzd.DoomGame()
    g.set_seed(layout.seed)
    g.set_doom_game_path(str(Path(vzd.__file__).parent / "freedoom2.wad"))
    g.set_doom_scenario_path(str(wad.resolve()))
    g.set_doom_map("map01")
    g.set_window_visible(False); g.set_sound_enabled(False)
    g.set_screen_format(vzd.ScreenFormat.RGB24)
    g.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    g.set_mode(vzd.Mode.PLAYER); g.set_episode_timeout(0)
    g.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA,
                             vzd.Button.LOOK_UP_DOWN_DELTA,
                             vzd.Button.MOVE_FORWARD_BACKWARD_DELTA])
    g.set_button_max_value(vzd.Button.TURN_LEFT_RIGHT_DELTA, 180)
    g.set_button_max_value(vzd.Button.LOOK_UP_DOWN_DELTA, 90)
    g.set_button_max_value(vzd.Button.MOVE_FORWARD_BACKWARD_DELTA, 20)
    g.add_game_args("+freelook 1")
    g.init(); g.new_episode()
    return g


def val(g, k): return float(g.get_game_variable(getattr(vzd.GameVariable, k)))


def close_loop(g, var, target, lo, hi, rate=1.0, tries=14, tol=0.6):
    """用按 tic 的封顶增益迭代逼近目标角度。"""
    for _ in range(tries):
        cur = val(g, var)
        err = wrap(target - cur) if var == "ANGLE" else (target - cur)
        if abs(err) < tol:
            return abs(err)
        v = float(np.clip(err / (rate * TICS), -60, 60))
        g.make_action([v, 0, 0] if var == "ANGLE" else [0, v, 0], TICS)
        new = val(g, var)
        got = wrap(new - cur) if var == "ANGLE" else (new - cur)
        if v != 0 and abs(got) > 1e-6:
            rate = abs(got) / (abs(v) * TICS)
            rate = max(rate, 0.2)
    return abs(wrap(target - val(g, var))) if var == "ANGLE" else abs(target - val(g, var))


def main():
    out = Path(os.environ["TEMP"]) / "r14cov"
    g = build(Layout("cov", 512, 105), out / "maps")
    dirs = eye_directions(DEFAULT_ROOT, 1771)
    base_angle = val(g, "ANGLE")
    base_cam = [val(g, "CAMERA_POSITION_X"), val(g, "CAMERA_POSITION_Y"), val(g, "CAMERA_POSITION_Z")]
    views = []
    yaw_tol = pitch_tol = 0.0
    for p in PITCHES:
        for off in AZIMUTHS:
            yaw_tol = max(yaw_tol, close_loop(g, "ANGLE", base_angle + off, -180, 180))
            pitch_tol = max(pitch_tol, close_loop(g, "PITCH", p, -30, 54, rate=1.0))
            cam = np.array([val(g, "CAMERA_POSITION_X"), val(g, "CAMERA_POSITION_Y"),
                            val(g, "CAMERA_POSITION_Z"), val(g, "CAMERA_ANGLE"),
                            val(g, "CAMERA_PITCH"), val(g, "CAMERA_FOV")])
            views.append((g.get_state().screen_buffer.copy(), cam))
    close_loop(g, "ANGLE", base_angle, -180, 180)
    close_loop(g, "PITCH", 0.0, -30, 54)
    rgb, covered = project_views(dirs, views, base_angle)
    drift = max(float(np.linalg.norm(c[:3] - np.array(base_cam))) for _, c in views)
    report = dict(eyes=int(len(dirs)), covered=int(covered.sum()), missing=int((~covered).sum()),
                  max_yaw_error_deg=float(yaw_tol), max_pitch_error_deg=float(pitch_tol),
                  max_camera_position_drift=drift,
                  pitch_levels_used=PITCHES,
                  camera_pitches=[round(float(c[4]), 2) for _, c in views])
    print(json.dumps(report, indent=2))
    (out / "coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.save(out / "eye_rgb.npy", rgb)
    g.close()


if __name__ == "__main__":
    main()