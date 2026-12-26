"""R35b: walk into MAP01 far enough to meet monsters, then test frozen R34 weights.

No actions from the brain; labels only score. Player is moved by scripted
forward walking so the scene contains real monsters at real ranges.
"""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
import vizdoom as vzd

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
import arena
from brain_tracking import Brain


def cam_of(g):
    return np.array([g.get_game_variable(k) for k in (
        vzd.GameVariable.CAMERA_POSITION_X, vzd.GameVariable.CAMERA_POSITION_Y,
        vzd.GameVariable.CAMERA_POSITION_Z, vzd.GameVariable.CAMERA_ANGLE,
        vzd.GameVariable.CAMERA_PITCH, vzd.GameVariable.CAMERA_FOV)])


def monsters(st, fov):
    out = []
    focal = 320 / (2 * np.tan(np.deg2rad(fov) / 2))
    for lab in st.labels:
        if lab.object_category.lower() in ('monster', 'player') and lab.object_category.lower() != 'self':
            pass
    for lab in st.labels:
        if lab.object_category.lower() == 'monster':
            cx = lab.x + lab.width / 2
            out.append(dict(name=lab.object_name,
                            bearing=float(np.degrees(np.arctan(((320 - 1) / 2 - cx) / focal))),
                            w=int(lab.width), h=int(lab.height)))
    return out


def main(out, walk_tics, burst):
    out.mkdir(parents=True, exist_ok=True)
    game = vzd.DoomGame()
    pkg = Path(vzd.__file__).parent
    game.load_config(str(pkg / 'scenarios' / 'freedoom2.cfg'))
    game.set_doom_game_path(str(pkg / 'freedoom2.wad'))
    game.set_doom_map('MAP01')
    game.set_doom_config_path(str(out / 'game.ini'))
    game.set_window_visible(False)
    game.set_sound_enabled(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
    game.set_labels_buffer_enabled(True)
    game.set_objects_info_enabled(True)
    game.set_seed(7)
    game.init()
    game.new_episode()
    game.send_game_command('fov 120')
    game.send_game_command('god')

    buttons = game.get_available_buttons()
    fw = buttons.index(vzd.Button.MOVE_FORWARD)
    n = len(buttons)
    brain = Brain(ROOT / 'runs' / 'r34-approach' / 'brain5.npz')

    samples, seen, saved = [], 0, 0
    act = [0] * n
    for t in range(walk_tics):
        act[fw] = 1 if (t // burst) % 4 != 3 else 0
        game.make_action(act, 1)
        st = game.get_state()
        if st is None:
            break
        fov = float(game.get_game_variable(vzd.GameVariable.CAMERA_FOV))
        mons = monsters(st, fov)
        if not mons:
            continue
        seen += 1
        cam = cam_of(game)
        frame = st.screen_buffer.copy()
        rgb, mask = arena.project_views(brain.net.directions, [(frame, cam)], 0)
        brain.motor.reset()
        turns = [brain.motor.step(rgb, mask)['turn'] for _ in range(6)]
        m = max(mons, key=lambda d: d['w'] * d['h'])
        samples.append(dict(t=t, monster=m['name'], bearing=m['bearing'], width=m['w'],
                            turn=float(np.mean(turns[2:])), turns=turns,
                            distance=None))
        if saved < 6 and m['w'] > 12:
            Image.fromarray(frame).resize((640, 480), Image.NEAREST).save(out / f'monster-{saved}.png')
            saved += 1
    game.close()
    json.dump(dict(samples=samples, frames_with_monster=seen), (out / 'walk.json').open('w'), indent=1)
    if samples:
        agree = sum(1 for s in samples if np.sign(s['turn']) == np.sign(s['bearing']) and abs(s['bearing']) > 3)
        scoreable = sum(1 for s in samples if abs(s['bearing']) > 3)
        print('frames', seen, 'monsters', len(samples), 'sign-agree', agree, '/', scoreable)
        print('mean |turn|', np.mean([abs(s['turn']) for s in samples]))
        print('median width', np.median([s['width'] for s in samples]))
    else:
        print('no monster frames', seen)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--walk', type=int, default=360)
    p.add_argument('--burst', type=int, default=20)
    a = p.parse_args()
    main(a.out, a.walk, a.burst)
