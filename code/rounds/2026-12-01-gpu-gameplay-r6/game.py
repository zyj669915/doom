"""Independent ViZDoom lanes; game truth is returned to the evaluator only."""
import concurrent.futures
import contextlib
from dataclasses import dataclass, asdict
import io
import json
import math
import multiprocessing
from pathlib import Path
import struct
import subprocess
import time
import zlib

import numpy as np


LOCK = 7
CONTROL = 30


@dataclass(frozen=True)
class Layout:
    name: str
    seed: int
    angle: float
    width: int = 68
    background: int = 14
    contrast: int = 232
    yaw: int = 0
    target_x: int = 384
    mode: str = "static"
    target: bool = True
    obstacle: bool = False

    @property
    def target_y(self):
        return round((self.target_x - 48) * math.tan(math.radians(self.angle)))


def pack(entries, path):
    stream = io.BytesIO()
    stream.write(b"\0" * 12)
    index = []
    for name, data in entries:
        index.append((stream.tell(), len(data), name.encode()))
        stream.write(data)
    directory = stream.tell()
    for offset, size, name in index:
        stream.write(struct.pack("<ii8s", offset, size, name))
    stream.seek(0)
    stream.write(struct.pack("<4sii", b"PWAD", len(entries), directory))
    path.write_bytes(stream.getvalue())


def texture(width, height, value, sprite=False):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), (value,) * 3).save(buf, format="PNG")
    data = buf.getvalue()
    if sprite:
        chunk = b"grAb" + struct.pack(">ii", width // 2, height)
        data = data[:33] + struct.pack(">I", 8) + chunk + struct.pack(">I", zlib.crc32(chunk)) + data[33:]
    return data


def layout_wad(layout, output, acc=None):
    x, y = layout.target_x, layout.target_y
    static = layout.mode in ("static", "move", "move_safe")
    points = [(0, -256), (0, 256), (x, 256), (x, y + layout.width // 2),
              (x, y - layout.width // 2), (x, -256)] if static else [
        (0, -256), (0, 256), (448, 256), (448, -256)]
    lines = ['namespace="ZDoom";']
    for px, py in points:
        lines.append(f"vertex {{x={px}.0; y={py}.0;}}")
    for i in range(len(points)):
        lines.append(f"linedef {{v1={i}; v2={(i + 1) % len(points)}; sidefront={i}; blocking=true;}}")
        panel = "MLAMP" if static and i == 3 and layout.target else "MDARK"
        lines.append(f'sidedef {{sector=0; texturemiddle="{panel}";}}')
    lines += ['sector {heightfloor=0; heightceiling=128; texturefloor="MDARK"; textureceiling="MDARK"; lightlevel=255;}',
              f'thing {{x=48.0; y=0.0; angle={layout.yaw}; type=1; skill1=true; skill2=true; skill3=true;'
              ' skill4=true; skill5=true; single=true;}']
    if layout.obstacle:
        # A blocking middle texture facing the start, left of the direct path.
        j = len(points)
        lines.extend(["vertex {x=162.0; y=35.0;}", "vertex {x=162.0; y=-35.0;}",
                      f"linedef {{v1={j}; v2={j + 1}; sidefront={j}; blocking=true;}}",
                      'sidedef {sector=0; texturemiddle="MBLOCK";}'])
    extras = []
    if not static and layout.target:
        if acc is None:
            raise ValueError("the pinned ACC binary is required for sprite scenarios")
        moving = layout.mode.startswith("motion") or layout.mode == "blink"
        actor = "R6Beacon" if moving else "R6Target"
        lines.append(f"thing {{x={x}.0; y={y}.0; height=20.0; type=17001; id=420; "
                     "skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}")
        decorate = f"""actor {actor} 17001 {{
            Radius 13
            Height 56
            Scale 1.5
            Health 20
            +NOGRAVITY
            {" +NOINTERACTION" if moving else "+SOLID +SHOOTABLE +ISMONSTER +COUNTKILL +NOBLOOD"}
            States {{
                Spawn:
                    FLYA A -1 Bright
                    Stop
                Death:
                    TNT1 A 1
                    Stop
            }}
        }}"""
        extras.extend([("DECORATE", decorate.encode()), ("S_START", b""),
                       ("FLYAA0", texture(layout.width, 39, min(255, layout.background + layout.contrast), True)),
                       ("S_END", b"")])
    lumps = [("MAP01", b""), ("TEXTMAP", "\n".join(lines).encode())]
    if not static and layout.target and moving:
        acs = output / (layout.name + ".acs")
        behavior = output / (layout.name + ".o")
        rng = np.random.default_rng(layout.seed)
        frames = np.arange(112)
        if layout.mode == "motion_left":
            center = y + 2 * (frames - LOCK)
        elif layout.mode == "motion_right":
            center = y - 2 * (frames - LOCK)
        elif layout.mode == "motion_return":
            center = y + 2 * np.where(frames < 28, frames - LOCK, 56 - frames - LOCK)
        elif layout.mode == "motion_random":
            velocity = rng.choice([-2, 2], size=12)
            center = y + np.cumsum(np.repeat(velocity, 10)[:len(frames)])
        else:
            center = np.full(len(frames), y)
        depth = np.full(len(frames), x)
        if layout.mode in ("motion_occlusion", "blink"):
            hidden = (frames >= 21) & (frames < 29) if layout.mode == "motion_occlusion" else (
                (frames < 16) | (frames >= 26))
            depth[hidden] = 20
        positions = ", ".join(f"{int(value)}.0" for value in np.clip(center, -210, 210))
        depths = ", ".join(f"{int(value)}.0" for value in depth)
        acs.write_text(f'''#include "zcommon.acs"
global int 1: targetY;
global int 2: targetX;
int pos[112] = {{ {positions} }};
int dep[112] = {{ {depths} }};
script 1 OPEN {{
    int k;
    for (k = 0; k < 112; k++) {{
        SetActorPosition(420, dep[k], pos[k], 20.0, FALSE);
        targetY = GetActorY(420);
        targetX = GetActorX(420);
        Delay(1);
    }}
}}
''', encoding="utf-8")
        subprocess.run([str(acc), "-i", str(acc.parent), str(acs), str(behavior)],
                       capture_output=True, text=True, check=True)
        lumps.append(("BEHAVIOR", behavior.read_bytes()))
    lumps.extend([("ENDMAP", b""), *extras, ("TX_START", b""),
                  ("MLAMP", texture(64, 64, min(255, layout.background + layout.contrast))),
                  ("MDARK", texture(64, 64, layout.background)),
                  ("MBLOCK", texture(64, 64, min(255, layout.background + 80))), ("TX_END", b"")])
    target = output / (layout.name + ".wad")
    pack(lumps, target)
    return target


class Arena:
    def __init__(self, worker_dir, layout, wad, timeout=100):
        import vizdoom as vzd

        self.layout = layout
        self.vzd = vzd
        self.game = game = vzd.DoomGame()
        self.tics = 0
        game.set_seed(layout.seed)
        game.set_doom_game_path(str(Path(vzd.__file__).parent / "freedoom2.wad"))
        game.set_doom_scenario_path(str(wad.resolve()))
        game.set_doom_map("map01")
        game.set_doom_config_path(str(worker_dir / f"{layout.name}.ini"))
        game.set_window_visible(False)
        game.set_sound_enabled(False)
        game.set_render_hud(False)
        game.set_render_weapon(False)
        game.set_screen_format(vzd.ScreenFormat.RGB24)
        game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        game.set_episode_timeout(timeout)
        game.set_mode(vzd.Mode.PLAYER)
        game.set_doom_skill(3)
        buttons = [vzd.Button.TURN_LEFT_RIGHT_DELTA]
        if layout.mode in ("attack", "blink", "combined"):
            buttons.append(vzd.Button.ATTACK)
        if layout.mode == "move":
            buttons.append(vzd.Button.MOVE_FORWARD)
        if layout.mode in ("move_safe", "combined"):
            buttons.append(vzd.Button.MOVE_FORWARD_BACKWARD_DELTA)
        self.buttons = buttons
        game.set_available_buttons(buttons)
        game.set_button_max_value(buttons[0], 6)
        if vzd.Button.MOVE_FORWARD_BACKWARD_DELTA in buttons:
            game.set_button_max_value(vzd.Button.MOVE_FORWARD_BACKWARD_DELTA, 24)
        game.set_living_reward(-0.001)
        try:
            game.init()
            game.new_episode()
        except BaseException:
            game.close()
            raise

    def obs(self):
        state = self.game.get_state()
        return None if state is None else state.screen_buffer

    def ground_truth(self):
        game, v = self.game, self.vzd.GameVariable
        x, y, yaw = (float(game.get_game_variable(value)) for value in (v.POSITION_X, v.POSITION_Y, v.ANGLE))
        target_x, target_y = self.layout.target_x, self.layout.target_y
        if self.layout.mode.startswith("motion") or self.layout.mode == "blink":
            if self.layout.target:
                target_x = self.vzd.doom_fixed_to_double(game.get_game_variable(v.USER2))
                target_y = self.vzd.doom_fixed_to_double(game.get_game_variable(v.USER1))
        error = (math.degrees(math.atan2(target_y - y, target_x - x)) - yaw + 180) % 360 - 180
        return dict(x=x, y=y, yaw=yaw, target_x=target_x, target_y=target_y,
                    error_deg=error, range=math.hypot(target_x - x, target_y - y),
                    visible=bool(self.layout.target and target_x > 48),
                    ammo=int(game.get_game_variable(v.AMMO2)),
                    hits=int(game.get_game_variable(v.HITCOUNT)),
                    kills=int(game.get_game_variable(v.KILLCOUNT)),
                    finished=game.is_episode_finished(), total_reward=game.get_total_reward())

    def step(self, action):
        turn, attack, forward = action
        v = self.vzd.Button
        actions = {v.TURN_LEFT_RIGHT_DELTA: turn, v.ATTACK: attack, v.MOVE_FORWARD: forward,
                   v.MOVE_FORWARD_BACKWARD_DELTA: forward}
        reward = self.game.make_action([float(actions[button]) for button in self.buttons], 1)
        self.tics += 1
        return self.obs(), self.ground_truth() | {"reward": reward}

    def close(self):
        self.game.close()


_GAMES = {}


def worker(verb, messages):
    if verb == "open":
        for lane, args in messages:
            if lane in _GAMES:
                _GAMES.pop(lane).close()
            _GAMES[lane] = Arena(*args)
        return [(lane, _GAMES[lane].obs()) for lane, _ in messages]
    if verb == "close":
        for lane in messages:
            arena = _GAMES.pop(lane, None)
            if arena is not None:
                arena.close()
        return []
    return [(lane, _GAMES[lane].step(action)) for lane, action in messages]


class GameBatch:
    """Up to four CPU workers, each owning a stable subset of lanes."""

    def __init__(self, batch, workers=4):
        self.n_workers = min(batch, workers)
        self.local = batch == 1
        self.open_lanes = set()
        self.executors = [] if self.local else [
            concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
            for _ in range(self.n_workers)
        ]

    def call(self, operation, payload):
        if operation == "open":
            self.open_lanes.update(lane for lane, _ in payload)
        if self.local:
            replies = dict(worker(operation, payload))
        else:
            shards = [[] for _ in range(self.n_workers)]
            for message in payload:
                lane = message if operation == "close" else message[0]
                shards[lane % self.n_workers].append(message)
            jobs = [ex.submit(worker, operation, shard) for ex, shard in zip(self.executors, shards) if shard]
            replies = dict(pair for job in jobs for pair in job.result(timeout=45))
        if operation == "close":
            self.open_lanes.difference_update(payload)
        return replies

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        try:
            if self.open_lanes:
                self.call("close", sorted(self.open_lanes))
        except Exception:
            if error is None:
                raise
        finally:
            for executor in self.executors:
                executor.shutdown(wait=True, cancel_futures=True)


def digest_episode(rows, layout, success_final=4, last_max=5):
    errors = np.array([abs(row["error_deg"]) for row in rows])
    visible = np.array([row["visible"] for row in rows])
    stable = visible & (errors <= last_max)
    first = int(np.flatnonzero(stable)[0] + 1) if stable.any() else None
    hidden_times = np.flatnonzero(~visible)
    capture = None
    if len(hidden_times) and hidden_times[-1] + 1 < len(rows):
        regained = np.flatnonzero(stable[hidden_times[-1] + 1:])
        if len(regained):
            capture = int(regained[0])
    turns = np.array([row["turn"] for row in rows])
    return dict(layout=asdict(layout), steps=len(rows),
                final_error_deg=float(errors[-1]), mean_error_deg=float(errors[visible].mean()) if visible.any() else None,
                total_stable_tics=int(stable.sum()), stable_fraction=float(stable.sum() / max(1, visible.sum())),
                target_lost_fraction=float(np.mean([row["active"] == 0 for row in rows if row["visible"]]))
                if visible.any() else None, reacquisition_tics=capture,
                turn_sign_changes=int(np.count_nonzero(turns[1:] * turns[:-1] < 0)),
                first_aligned_tic=first, success=bool(errors[-1] <= success_final and
                len(errors) >= 5 and np.all(errors[-5:] <= last_max)), rows=rows)


def write_gif(path, frames):
    from PIL import Image

    if frames:
        pictures = [Image.fromarray(frame).resize((320, 240)) for frame in frames]
        pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=100, loop=0)
