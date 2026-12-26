"""R40 补采：原版 Freedoom 2 原生关卡，固定按键脚本，不带任何按怪物方向纠偏。

三条预设：走到开阔处边走边打、原地左右扫射引怪、前进加侧移。目的是把怪物引到
近处（画面尺寸变大）并出现居中遭遇，补充左/右/居中三类样本。采集端不看脑网输出。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import vizdoom as v

PKG = Path(v.__file__).parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_game(ini, seed):
    g = v.DoomGame()
    g.load_config(str(PKG / 'scenarios' / 'freedoom2.cfg'))
    g.set_doom_game_path(str(PKG / 'freedoom2.wad'))
    g.set_doom_config_path(str(Path(ini).resolve()))
    g.set_window_visible(False)
    g.set_sound_enabled(False)
    g.set_screen_format(v.ScreenFormat.RGB24)
    g.set_labels_buffer_enabled(True)
    g.set_seed(seed)
    g.init()
    return g


def keys(t, route):
    if route == 4:
        return []
    if route >= 5:
        # Strictly open-loop approach followed by a no-button interval.
        if t < 35: return ['MOVE_FORWARD'] + (['USE'] if t<4 else [])
        if t < 35+abs(route-6)*6: return ['TURN_LEFT' if route<6 else 'TURN_RIGHT']
        return []
    out = []
    phase = t % 200
    if route == 0:                      # 前进，间歇扫视与开火
        if phase < 120:
            out.append('MOVE_FORWARD')
        elif phase < 150:
            out.append('TURN_LEFT')
        else:
            out.append('TURN_RIGHT')
        if t % 40 < 5:
            out.append('ATTACK')
    elif route == 1:                    # 原地左右扫射，把怪引到面前
        out.append('TURN_LEFT' if t % 220 < 110 else 'TURN_RIGHT')
        if t % 18 < 4:
            out.append('ATTACK')
    elif route == 2:                    # 前进加侧移，制造斜向接近
        if phase < 90:
            out.append('MOVE_FORWARD')
        elif phase < 130:
            out.append('MOVE_LEFT')
        else:
            out.append('MOVE_RIGHT')
        if t % 26 < 5:
            out.append('ATTACK')
    elif route == 3:  # legacy intermittent movement and shots
        if t % 64 < 6:
            out.append('ATTACK')
        if t % 300 < 2:
            out.append('MOVE_FORWARD')
    if t % 137 < 4:
        out.append('USE')
    return out


def capture(g, m, route, tics, stride):
    g.set_doom_map('MAP%02d' % m)
    g.new_episode()
    buttons = [b.name for b in g.get_available_buttons()]
    frames, masks, rows = [], [], []
    for t in range(tics):
        if g.is_episode_finished() or g.is_player_dead():
            break
        if t % stride == 0:
            s = g.get_state()
            if s is None:
                break
            f = s.screen_buffer.copy()
            objects = []
            for lab in s.labels:
                if lab.object_category.lower() != 'monster' or not (0 < lab.value < 255):
                    continue
                yy, xx = np.where(s.labels_buffer == lab.value)
                if len(xx) == 0:
                    continue
                objects.append(dict(name=lab.object_name, id=int(lab.object_id), value=int(lab.value),
                                    area=len(xx), w=int(np.ptp(xx)) + 1, h=int(np.ptp(yy)) + 1,
                                    cx=float((xx.min() + xx.max()) / 2), cy=float((yy.min() + yy.max()) / 2)))
            frames.append(f)
            masks.append(s.labels_buffer.copy())
            rows.append(dict(map=m, route=route, t=t,
                             fov=g.get_game_variable(v.GameVariable.CAMERA_FOV),
                             camera=[g.get_game_variable(getattr(v.GameVariable, 'CAMERA_'+k)) for k in ('POSITION_X','POSITION_Y','POSITION_Z','ANGLE','PITCH')],
                             keys=keys(t,route),yaw=g.get_game_variable(v.GameVariable.CAMERA_ANGLE),
                             objects=objects, hash=hashlib.sha256(f).hexdigest()))
        pressed = keys(t, route)
        g.make_action([int(b in pressed) for b in buttons], 1)
    return frames, masks, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--maps', default='4,11,17,18,19,20')
    p.add_argument('--routes', default='0,1,2')
    p.add_argument('--seeds', default='401,402')
    p.add_argument('--tics', type=int, default=1200)
    p.add_argument('--stride', type=int, default=6)
    p.add_argument('--ini', default='runs/r37/native.ini')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    maps = [int(x) for x in a.maps.split(',')]
    routes = [int(x) for x in a.routes.split(',')]
    stats = []
    for seed in [int(x) for x in a.seeds.split(',')]:
        g = open_game(a.ini, seed)
        try:
            for route in routes:
                for m in maps:
                    tag = f'm{m:02d}-r{route}-s{seed}'
                    if (a.out / f'{tag}.json').exists():
                        continue
                    frames, masks, rows = capture(g, m, route, a.tics, a.stride)
                    if not frames:
                        continue
                    np.savez_compressed(a.out / f'{tag}.npz', frames=frames, masks=masks)
                    (a.out / f'{tag}.json').write_text(json.dumps(rows), encoding='utf-8')
                    big = sum(1 for r in rows for o in r['objects'] if min(o['w'], o['h']) >= 32)
                    cen = sum(1 for r in rows for o in r['objects']
                              if min(o['w'], o['h']) >= 24 and abs(np.degrees(np.arctan((159.5 - o['cx']) / 160))) <= 2)
                    stats.append(dict(tag=tag, frames=len(frames), big=big, center=cen))
                    print(json.dumps(stats[-1], ensure_ascii=False), flush=True)
        finally:
            g.close()
    (a.out / 'collect.json').write_text(json.dumps(dict(version=v.__version__, wad=sha(PKG / 'freedoom2.wad'),
                                                        episodes=stats), indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
