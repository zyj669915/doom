"""R5 panel renderer: one WAD per target angle, deterministic."""
from __future__ import annotations

import io
import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image
import vizdoom as vzd

WAD_DIR = Path(r"D:\doom\diagnostics\2026-12-01-full-vision-r5\wads")


def pack_wad(path, target_deg, distance=336.0):
    y = distance * math.tan(math.radians(target_deg))
    points = [(0, -256), (0, 256), (384, 256), (384, y + 34), (384, y - 34), (384, -256)]
    text = ['namespace="ZDoom";']
    for px, py in points:
        text.append(f"vertex {{x={float(px):.0f}; y={float(py):.0f};}}")
    for i in range(len(points)):
        text.append(f"linedef {{v1={i}; v2={(i+1)%len(points)}; sidefront={i}; blocking=true;}}")
        text.append(f'sidedef {{sector=0; texturemiddle="{"MLAMP" if i == 3 else "MDARK"}";}}')
    text += ['sector {heightfloor=0; heightceiling=128; texturefloor="MDARK"; textureceiling="MDARK"; lightlevel=255;}',
             'thing {x=48.0; y=0.0; angle=0; type=1; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}']

    def tex(value):
        buf = io.BytesIO(); Image.new("RGB", (64, 64), (value, value, value)).save(buf, format="PNG")
        return buf.getvalue()

    entries = [("MAP01", b""), ("TEXTMAP", "\n".join(text).encode()), ("ENDMAP", b""),
               ("TX_START", b""), ("MLAMP", tex(246)), ("MDARK", tex(14)), ("TX_END", b"")]
    stream = io.BytesIO(); stream.write(b"\0" * 12); index = []
    for name, data in entries:
        index.append((stream.tell(), len(data), name.encode())); stream.write(data)
    directory = stream.tell()
    for offset, n, name in index:
        stream.write(struct.pack("<ii8s", offset, n, name))
    stream.seek(0); stream.write(struct.pack("<4sii", b"PWAD", len(entries), directory))
    path.write_bytes(stream.getvalue())


def wad_for(target_deg):
    WAD_DIR.mkdir(exist_ok=True)
    path = WAD_DIR / f"panel_{target_deg:+.0f}.wad"
    if not path.exists():
        pack_wad(path, target_deg)
    return path


class PanelRenderer:
    def __init__(self, seed, target_deg):
        self.game = vzd.DoomGame()
        path = wad_for(target_deg)
        iwad = Path(vzd.__file__).parent / "freedoom2.wad"
        self.game.set_seed(seed)
        self.game.set_doom_game_path(str(iwad.resolve()))
        self.game.set_doom_scenario_path(str(path.resolve()))
        self.game.set_doom_map("map01")
        self.game.set_window_visible(False)
        self.game.set_sound_enabled(False)
        self.game.set_render_hud(False); self.game.set_render_weapon(False)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        self.game.set_episode_timeout(100)
        self.game.set_mode(vzd.Mode.PLAYER)
        self.game.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA])
        self.game.set_button_max_value(vzd.Button.TURN_LEFT_RIGHT_DELTA, 6)
        self.game.init(); self.game.new_episode()

    def act(self, turn):
        self.game.make_action([float(turn)], 1)

    def pixels(self):
        return self.game.get_state().screen_buffer.copy()

    def pose(self):
        g = self.game
        x = float(g.get_game_variable(vzd.GameVariable.POSITION_X))
        y = float(g.get_game_variable(vzd.GameVariable.POSITION_Y))
        yaw = float(g.get_game_variable(vzd.GameVariable.ANGLE))
        return x, y, yaw

    def close(self):
        self.game.close()


