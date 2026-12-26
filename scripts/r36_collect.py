"""R36 collector: stock maps, monster-attracting walk, map-level split.

No game content is modified. The walker only produces scenes; the brain never
drives the game here. Firing is used to wake monsters so they approach from
several bearings, exactly as a player would.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import vizdoom as vzd

ROOT = Path(r'D:\doom')
FOV = 120.0

TRAIN = ['MAP01', 'MAP02', 'MAP03', 'MAP04', 'MAP05', 'MAP06', 'MAP07', 'MAP08',
         'MAP09', 'MAP10', 'MAP11', 'MAP12', 'MAP13', 'MAP14', 'MAP15', 'MAP16']
DEV = ['MAP17', 'MAP18', 'MAP19', 'MAP20']
TEST = ['MAP21', 'MAP22', 'MAP23', 'MAP24', 'MAP25', 'MAP26', 'MAP27', 'MAP28']


def cam_of(g):
    return [float(g.get_game_variable(k)) for k in (
        vzd.GameVariable.CAMERA_POSITION_X, vzd.GameVariable.CAMERA_POSITION_Y,
        vzd.GameVariable.CAMERA_POSITION_Z, vzd.GameVariable.CAMERA_ANGLE,
        vzd.GameVariable.CAMERA_PITCH, vzd.GameVariable.CAMERA_FOV)]


def monsters(state, fov):
    focal = 320 / (2 * np.tan(np.deg2rad(fov) / 2))
    out = []
    for lab in state.labels:
        if lab.object_category.lower() != 'monster':
            continue
        cx = lab.x + lab.width / 2
        out.append(dict(name=lab.object_name, w=float(lab.width), h=float(lab.height),
                        bearing=float(np.degrees(np.arctan(((320 - 1) / 2 - cx) / focal)))))
    return out


def collect(out, maps, tics, max_mon, max_empty, seed, mode='walk'):
    game = vzd.DoomGame()
    pkg = Path(vzd.__file__).parent
    game.load_config(str(pkg / 'scenarios' / 'freedoom2.cfg'))
    game.set_doom_game_path(str(pkg / 'freedoom2.wad'))
    game.set_doom_config_path(str(out / 'game.ini'))
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_labels_buffer_enabled(True)
    game.set_objects_info_enabled(True)
    game.set_seed(seed)
    game.init()
    btns = game.get_available_buttons()
    fw, tl, tr, atk = (btns.index(b) for b in (vzd.Button.MOVE_FORWARD, vzd.Button.TURN_LEFT,
                                               vzd.Button.TURN_RIGHT, vzd.Button.ATTACK))
    n = len(btns)
    table = {}
    for name in maps:
        game.set_doom_map(name)
        game.new_episode()
        game.send_game_command('fov %g' % FOV)
        game.send_game_command('god')
        frames, cams, rows = [], [], []
        mon = emp = 0
        for t in range(tics):
            act = [0] * n
            if mode == 'walk':
                phase = (t // 22) % 6
                if phase in (0, 3):
                    act[fw] = 1
                elif phase == 1:
                    act[tl] = 1
                elif phase == 2:
                    act[tr] = 1
                if t % 47 == 0:
                    act[atk] = 1
            else:
                # Stand and attract: sweep the view, fire to wake monsters.
                if (t // 40) % 2 == 0:
                    act[tl] = 1
                else:
                    act[tr] = 1
                if t % 37 == 0:
                    act[atk] = 1
            game.make_action(act, 1)
            st = game.get_state()
            if st is None:
                break
            fov = float(game.get_game_variable(vzd.GameVariable.CAMERA_FOV))
            mons = monsters(st, fov)
            big = [m for m in mons if m['w'] >= 6]
            if big and mon < max_mon:
                mon += 1
            elif not mons and t % 9 == 0 and emp < max_empty:
                emp += 1
            else:
                continue
            frames.append(st.screen_buffer.copy())
            cams.append(cam_of(game))
            rows.append(dict(tic=t, monsters=mons))
        tag = name if mode == 'walk' else f'attract-{name}'
        np.savez_compressed(out / f'{tag}.npz', frames=np.stack(frames), cams=np.stack(cams))
        (out / f'{tag}.json').write_text(json.dumps(rows), encoding='utf-8')
        table[tag] = dict(scenes=len(rows), monster=mon, empty=emp)
        print(tag, table[tag], flush=True)
    game.close()
    return table


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--split', choices=['train', 'dev', 'test'], default='train')
    p.add_argument('--tics', type=int, default=900)
    p.add_argument('--max-mon', type=int, default=110)
    p.add_argument('--max-empty', type=int, default=25)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--mode', choices=['walk', 'attract'], default='walk')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    maps = dict(train=TRAIN, dev=DEV, test=TEST)[a.split]
    table = collect(a.out, maps, a.tics, a.max_mon, a.max_empty, a.seed, a.mode)
    (a.out / f'{a.split}.json').write_text(json.dumps(table, indent=1), encoding='utf-8')
