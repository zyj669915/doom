"""R35 probe: what the fly's eye actually receives on a stock Freedoom 2 map.

Frozen R34 weights. No training, no actions submitted, no external detector.
Labels are used only for scoring.
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import vizdoom as vzd

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
import arena
from brain_tracking import Brain

FOV = 120.0


def capture(out, tics, mapname):
    game = vzd.DoomGame()
    pkg = Path(vzd.__file__).parent
    game.load_config(str(pkg / 'scenarios' / 'freedoom2.cfg'))
    game.set_doom_game_path(str(pkg / 'freedoom2.wad'))
    game.set_doom_map(mapname)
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
    frames, meta = [], []
    nbtn = game.get_available_buttons_size()
    for i in range(tics):
        game.make_action([0] * nbtn, 1)
        st = game.get_state()
        if st is None:
            break
        fov = float(game.get_game_variable(vzd.GameVariable.CAMERA_FOV))
        cam = np.array([game.get_game_variable(k) for k in (
            vzd.GameVariable.CAMERA_POSITION_X, vzd.GameVariable.CAMERA_POSITION_Y,
            vzd.GameVariable.CAMERA_POSITION_Z, vzd.GameVariable.CAMERA_ANGLE,
            vzd.GameVariable.CAMERA_PITCH, vzd.GameVariable.CAMERA_FOV)])
        mons = []
        for lab in st.labels:
            if lab.object_category.lower() == 'monster':
                cx = lab.x + lab.width / 2
                focal = 320 / (2 * np.tan(np.deg2rad(fov) / 2))
                mons.append(dict(name=lab.object_name, bearing=float(np.degrees(np.arctan(((320 - 1) / 2 - cx) / focal))),
                                 w=int(lab.width), h=int(lab.height), value=int(lab.value)))
        frames.append(st.screen_buffer.copy())
        meta.append(dict(tic=int(st.tic), fov=fov, cam=cam.tolist(), monsters=mons,
                         health=float(game.get_game_variable(vzd.GameVariable.HEALTH)),
                         pos=[float(game.get_game_variable(vzd.GameVariable.POSITION_X)),
                              float(game.get_game_variable(vzd.GameVariable.POSITION_Y))]))
    game.close()
    np.savez_compressed(out / 'frames.npz', frames=np.stack(frames))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return frames, meta


def retina(brain, frame, cam, pool=0):
    net = brain.net
    if pool <= 0:
        rgb, mask = arena.project_views(net.directions, [(frame, cam)], 0)
        return rgb, mask
    acc = np.zeros((len(net.directions), 3), np.float64)
    cnt = np.zeros(len(net.directions))
    for du in (-pool, 0, pool):
        for dv in (-pool, 0, pool):
            c = cam.copy()
            c[3] += du
            c[4] += dv
            rgb, mask = arena.project_views(net.directions, [(frame, c)], 0)
            acc += rgb * mask[:, None]
            cnt += mask
    ok = cnt > 0
    out = np.zeros((len(net.directions), 3), np.float32)
    out[ok] = (acc[ok] / cnt[ok, None]).astype(np.float32)
    return out, ok


def mosaic(rgb, mask, dirs, size=(720, 240), fov_deg=120.0, pitch_mid=0.0):
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    w, h = size
    img = np.full((h, w, 3), 30, np.uint8)
    inside = mask & (np.abs(az) <= fov_deg / 2) & (np.abs(el) <= 40)
    xs = ((az + fov_deg / 2) / fov_deg * (w - 1)).astype(int)[inside]
    ys = ((40 - el) / 80 * (h - 1)).astype(int)[inside]
    img[ys, xs] = (rgb[inside] * 255).astype(np.uint8)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            img[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] = (rgb[inside] * 255).astype(np.uint8)
    return Image.fromarray(img)


def main(out, tics, mapname):
    out.mkdir(parents=True, exist_ok=False)
    frames, meta = capture(out, tics, mapname)
    brain = Brain(ROOT / 'runs' / 'r34-approach' / 'brain5.npz')
    dirs = brain.net.directions
    # geometry of the eye
    az = np.degrees(np.arctan2(dirs[:, 1], dirs[:, 0]))
    el = np.degrees(np.arcsin(np.clip(dirs[:, 2], -1, 1)))
    inside = (np.abs(az) <= FOV / 2)
    geom = dict(columns=int(len(dirs)), inside_fov=int(inside.sum()),
                azimuth_span=[float(az.min()), float(az.max())],
                elevation_span=[float(el.min()), float(el.max())],
                median_el_inside=float(np.median(el[inside])),
                screen_pixels=int(frames[0].shape[0] * frames[0].shape[1]))

    # timing
    f0, m0 = retina(brain, frames[0], np.array(meta[0]['cam']))
    t0 = time.perf_counter()
    for _ in range(5):
        brain.step(frames[0])
    step_ms = (time.perf_counter() - t0) / 5 * 1000
    brain.motor.reset()

    rows = []
    for i, (fr, m) in enumerate(zip(frames, meta)):
        rgb, mask = retina(brain, fr, np.array(m['cam']))
        if i == 0:
            np.savez_compressed(out / 'retina0.npz', rgb=rgb, mask=mask)
        brain.motor.reset()
        turns = [brain.motor.step(rgb, mask)['turn'] for _ in range(6)]
        rows.append(dict(i=i, monsters=m['monsters'], turns=turns,
                         mean_turn=float(np.mean(turns[3:])),
                         cum=float(np.sum(turns))))
    json.dump(dict(geometry=geom, step_ms=step_ms, frames=len(frames), rows=rows),
              (out / 'retina.json').open('w', encoding='utf-8'), indent=1)

    # images
    Image.fromarray(frames[0]).resize((640, 480), Image.NEAREST).save(out / '01-render.png')
    rgb, mask = retina(brain, frames[0], np.array(meta[0]['cam']))
    mosaic(rgb, mask, dirs).resize((720, 360), Image.NEAREST).save(out / '02-native-mosaic.png')
    rgb3, mask3 = retina(brain, frames[0], np.array(meta[0]['cam']), pool=0.35)
    mosaic(rgb3, mask3, dirs).resize((720, 360), Image.NEAREST).save(out / '03-pooled-mosaic.png')
    print(json.dumps(dict(geometry=geom, step_ms=step_ms,
                          empty=[r['mean_turn'] for r in rows if not r['monsters']][:20],
                          monster=[(r['monsters'][0]['bearing'], r['mean_turn']) for r in rows if r['monsters']][:20]),
                     indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--tics', type=int, default=120)
    p.add_argument('--map', default='MAP01')
    a = p.parse_args()
    main(a.out, a.tics, a.map)
