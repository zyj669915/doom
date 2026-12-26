"""R35 stage 1 in two passes: collect stock-map scenes, then score frozen weights.

Pass A (collect) never runs the brain. Pass B (score) never starts the engine.
Stock freedoom2.wad / cfg / HUD / weapon / lighting / monster behaviour untouched.
Labels are used for scoring only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import vizdoom as vzd

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
import arena
from brain_tracking import Brain
from retina import project_pooled

FOV = 120.0


def cam_of(g):
    return np.array([g.get_game_variable(k) for k in (
        vzd.GameVariable.CAMERA_POSITION_X, vzd.GameVariable.CAMERA_POSITION_Y,
        vzd.GameVariable.CAMERA_POSITION_Z, vzd.GameVariable.CAMERA_ANGLE,
        vzd.GameVariable.CAMERA_PITCH, vzd.GameVariable.CAMERA_FOV)])


def visible_monsters(state, fov):
    focal = 320 / (2 * np.tan(np.deg2rad(fov) / 2))
    out = []
    for lab in state.labels:
        if lab.object_category.lower() != 'monster':
            continue
        cx = lab.x + lab.width / 2
        out.append(dict(name=lab.object_name, w=float(lab.width), h=float(lab.height),
                        bearing=float(np.degrees(np.arctan(((320 - 1) / 2 - cx) / focal)))))
    return out


def collect(out, maps, tics, max_monster, max_empty):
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
    game.set_seed(7)
    game.init()
    btns = game.get_available_buttons()
    fw, turn_l, turn_r = (btns.index(b) for b in (vzd.Button.MOVE_FORWARD, vzd.Button.TURN_LEFT, vzd.Button.TURN_RIGHT))
    n = len(btns)
    summary = {}
    for name in maps:
        game.set_doom_map(name)
        game.new_episode()
        game.send_game_command('fov %g' % FOV)
        game.send_game_command('god')
        frames, cams, rows = [], [], []
        seen_mon, seen_emp, last = 0, 0, None
        for t in range(tics):
            act = [0] * n
            phase = (t // 26) % 5
            act[fw if phase in (0, 1, 3) else (turn_l if phase == 2 else turn_r)] = 1
            game.make_action(act, 1)
            st = game.get_state()
            if st is None:
                break
            pos = (game.get_game_variable(vzd.GameVariable.POSITION_X),
                   game.get_game_variable(vzd.GameVariable.POSITION_Y))
            if last is not None and abs(pos[0] - last[0]) + abs(pos[1] - last[1]) < .02:
                game.make_action([0] * n, 8)
            last = pos
            fov = float(game.get_game_variable(vzd.GameVariable.CAMERA_FOV))
            mons = visible_monsters(st, fov)
            if mons and seen_mon < max_monster:
                seen_mon += 1
            elif not mons and seen_emp < max_empty and t % 10 == 0:
                seen_emp += 1
            else:
                continue
            frames.append(st.screen_buffer.copy())
            cams.append(cam_of(game))
            rows.append(dict(tic=t, monsters=mons))
        np.savez_compressed(out / f'{name}.npz', frames=np.stack(frames), cams=np.stack(cams))
        (out / f'{name}.json').write_text(json.dumps(rows), encoding='utf-8')
        summary[name] = dict(scenes=len(rows), monster=sum(1 for r in rows if r['monsters']))
        print(name, summary[name], flush=True)
    game.close()
    (out / 'collect.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


def score(out, steps, pool_radius):
    brain = Brain(ROOT / 'runs' / 'r34-approach' / 'brain5.npz')
    start = max(0, steps - 3)
    rows = []
    for path in sorted(out.glob('MAP*.npz')):
        meta = json.loads((out / (path.stem + '.json')).read_text(encoding='utf-8'))
        z = np.load(path)
        for i, (frame, cam) in enumerate(zip(z['frames'], z['cams'])):
            rec = meta[i]
            entry = dict(map=path.stem, monsters=rec['monsters'])
            rgb, mask = arena.project_views(brain.net.directions, [(frame, cam)], 0)
            brain.motor.reset()
            t = [brain.motor.step(rgb, mask)['turn'] for _ in range(steps)]
            entry['point'] = float(np.mean(t[start:]))
            rgb, mask, _ = project_pooled(brain.net.directions, frame, cam, radius=pool_radius)
            brain.motor.reset()
            t = [brain.motor.step(rgb, mask)['turn'] for _ in range(steps)]
            entry['pool'] = float(np.mean(t[start:]))
            rows.append(entry)
        print('scored', path.stem, len(rows), flush=True)
        (out / 'score.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    return rows


def summarize(rows, key):
    mon = [r for r in rows if r['monsters']]
    emp = [r for r in rows if not r['monsters']]
    scoreable = [r for r in mon if abs(max(r['monsters'], key=lambda m: abs(m['bearing']))['bearing']) > 3]
    agree = sum(1 for r in scoreable
                if np.sign(r[key]) == np.sign(max(r['monsters'], key=lambda m: abs(m['bearing']))['bearing']))
    return dict(scenes=len(rows), monster_scenes=len(mon), empty_scenes=len(emp),
                scoreable=len(scoreable), sign_agree=agree,
                mean_abs_empty=float(np.mean([abs(r[key]) for r in emp])) if emp else None,
                median_abs_empty=float(np.median([abs(r[key]) for r in emp])) if emp else None,
                mean_abs_monster=float(np.mean([abs(r[key]) for r in mon])) if mon else None)


def main(mode, out, maps, tics, steps, max_monster, max_empty, pool_radius):
    out.mkdir(parents=True, exist_ok=True)
    if mode == 'collect':
        collect(out, maps, tics, max_monster, max_empty)
        return
    rows = score(out, steps, pool_radius)
    report = dict(front_end=dict(fov=FOV, steps=steps, pool_radius=pool_radius),
                  point=summarize(rows, 'point'), pool=summarize(rows, 'pool'))
    (out / 'summary.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['collect', 'score'])
    p.add_argument('out', type=Path)
    p.add_argument('--maps', nargs='+', default=['MAP01', 'MAP02', 'MAP03', 'MAP04'])
    p.add_argument('--tics', type=int, default=420)
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--max-monster', type=int, default=40)
    p.add_argument('--max-empty', type=int, default=25)
    p.add_argument('--pool-radius', type=int, default=2)
    a = p.parse_args()
    main(a.mode, a.out, a.maps, a.tics, a.steps, a.max_monster, a.max_empty, a.pool_radius)
