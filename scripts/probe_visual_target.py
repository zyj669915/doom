"""Measure retinal coverage and neural activity from fixed-camera Doom frames."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / 'code' / 'rounds' / '2026-12-07-r17-interface-repair'
sys.path.insert(0, str(EXPERIMENTS))
from closed_loop import await_closed_engine, visible_vizdoom_processes  # noqa: E402
from hybrid_runtime import GradedT4T5Runtime  # noqa: E402
from r18_acceptance import ColourConnectome, DEFAULT_ROOT, arena, digest, read_graph, write_json  # noqa: E402
from r19_motion_audit import advance_main, contrast_input, read_json  # noqa: E402


FOV = 120.0
SIZES = (3, 5, 10, 20)
CELL_TYPES = ('LC10a', 'LC11', 'LC16', 'LC4')
SCREEN_SHIFT_PIXELS = 4.0
GROWTH_MIN_PIXELS = 8.0
GROWTH_MIN_FRACTION = 0.25
RECORDED_BACKGROUND = (EXPERIMENTS / 'r18_behavior_20261208-200451' /
                       'explore_graded-t4t5_biological_normal' / 'raw.npz')


def capture_doom(output, scenario, steps):
    """Advance two game tics per frame with a fixed camera and no submitted actions."""
    lock = EXPERIMENTS / 'r17_vizdoom_run.lock'
    owned = False
    game = None
    started = False
    records, frames, silhouettes = [], [], []
    try:
        with lock.open('x', encoding='utf-8') as handle:
            owned = True
            handle.write(str(os.getpid()))
        if visible_vizdoom_processes():
            raise RuntimeError('ViZDoom process already visible')
        vd = arena.vzd
        package = Path(vd.__file__).parent
        game = vd.DoomGame()
        game.load_config(str(package / 'scenarios' / f'{scenario}.cfg'))
        game.set_doom_game_path(str(package / 'freedoom2.wad'))
        game.set_doom_config_path(str(output / 'game.ini'))
        game.set_window_visible(False)
        game.set_sound_enabled(False)
        game.set_render_hud(False)
        game.set_render_weapon(False)
        game.set_screen_format(vd.ScreenFormat.RGB24)
        game.set_screen_resolution(vd.ScreenResolution.RES_320X240)
        game.set_labels_buffer_enabled(True)
        game.set_objects_info_enabled(True)
        game.set_seed(41027)
        game.init()
        started = True
        game.new_episode()
        game.set_action([0] * game.get_available_buttons_size())
        game.send_game_command(f'fov {FOV}')
        start_yaw = game.get_game_variable(vd.GameVariable.CAMERA_ANGLE)
        for _ in range(steps + 35):
            state = game.get_state()
            if state is None:
                break
            fov = game.get_game_variable(vd.GameVariable.CAMERA_FOV)
            pitch = game.get_game_variable(vd.GameVariable.CAMERA_PITCH)
            yaw = game.get_game_variable(vd.GameVariable.CAMERA_ANGLE)
            if abs(fov - FOV) <= 1 and abs(pitch) <= 1 and abs(arena.wrap(yaw - start_yaw)) <= 1:
                monsters = [label for label in state.labels if label.object_category.lower() == 'monster']
                camera_xy = [game.get_game_variable(key) for key in
                             (vd.GameVariable.CAMERA_POSITION_X, vd.GameVariable.CAMERA_POSITION_Y)]
                objects = {obj.id: obj for obj in state.objects}
                labels = []
                for label in monsters:
                    obj = objects.get(label.object_id)
                    record = dict(id=label.object_id, name=label.object_name, value=label.value,
                                  x=label.x, y=label.y, width=label.width, height=label.height)
                    if obj is not None:
                        record['range_xy'] = float(np.hypot(obj.position_x - camera_xy[0], obj.position_y - camera_xy[1]))
                    labels.append(record)
                frames.append(state.screen_buffer.copy())
                silhouettes.append(state.labels_buffer.copy())
                records.append(dict(tic=state.tic, fov=fov, yaw=yaw, pitch=pitch, camera_xy=camera_xy, monsters=labels))
                if len(records) >= steps:
                    break
            game.advance_action(2)
    except UnicodeDecodeError as exc:
        raise RuntimeError(exc.object.decode('gb18030', errors='replace')) from exc
    finally:
        try:
            if game is not None:
                game.close()
            if started:
                await_closed_engine()
        finally:
            if owned:
                lock.unlink()

    if not frames:
        raise RuntimeError('No fixed-camera frames collected')
    frames = np.stack(frames)
    silhouettes = np.stack(silhouettes)
    np.savez_compressed(output / 'doom_capture.npz', rgb=frames, labels=silhouettes)
    write_json(output / 'doom_capture.json', dict(scenario=scenario, frames=records))
    return replay_doom(output)


def motion_summary(masks, observations):
    """Report signed area trends separately from translation; neither gates coverage."""
    areas = np.asarray([np.count_nonzero(mask) for mask in masks])
    visible = np.flatnonzero(areas)
    if len(visible) == 0:
        raise ValueError('Tracked label has no matching silhouette pixels')
    centers = [np.asarray(np.nonzero(masks[i])).mean(axis=1) for i in visible]
    vertical, horizontal = np.ptp(centers, axis=0)
    window = max(1, len(visible) // 3)
    early = float(np.median(areas[visible[:window]]))
    late = float(np.median(areas[visible[-window:]]))
    delta = late - early
    fraction = delta / early
    # Sustained pixel-area growth can flag a looming candidate, but an animation
    # or change in occlusion can also grow the visible silhouette.
    growth = len(visible) >= 8 and delta >= GROWTH_MIN_PIXELS and fraction >= GROWTH_MIN_FRACTION
    result = dict(visible_frames=len(visible), horizontal_centroid_span_pixels=float(horizontal),
                  vertical_centroid_span_pixels=float(vertical),
                  horizontal_shift_detected=bool(horizontal >= SCREEN_SHIFT_PIXELS),
                  early_median_silhouette_pixels=early, late_median_silhouette_pixels=late,
                  area_growth_fraction=fraction, sustained_screen_growth_candidate=bool(growth))
    distance = [observations[i].get('range_xy') for i in visible]
    if all(value is not None for value in distance):
        result['early_median_world_distance_xy'] = float(np.median(distance[:window]))
        result['late_median_world_distance_xy'] = float(np.median(distance[-window:]))
    return result


def replay_doom(directory):
    capture = directory / 'doom_capture.npz'
    annotation = directory / 'doom_capture.json'
    with np.load(capture, allow_pickle=False) as data:
        frames, labels = data['rgb'], data['labels']
    info = read_json(annotation)
    records = info['frames']
    if frames.ndim != 4 or frames.shape[-1] != 3 or labels.shape != frames.shape[:-1] or len(records) != len(frames):
        raise ValueError('Captured RGB, silhouettes and metadata must have matching frame counts and dimensions')
    frame_ids = [record['tic'] for record in records]
    if len(frame_ids) < 8 or np.any(np.diff(frame_ids) <= 0):
        raise ValueError('Expected at least 8 captured frames in increasing tic order')

    tracks = {}
    for i, (pixels, record) in enumerate(zip(labels, records, strict=True)):
        for target in record['monsters']:
            mask = pixels == target['value']
            if mask.any():
                tracks.setdefault(target['id'], {})[i] = (target, mask)
    if not tracks:
        raise RuntimeError('Captured frames, but no visible monster silhouette was labelled')

    # Use the longest visible track. Never cherry-pick a time window based on the
    # downstream activity, and keep motion status independent of usability.
    actor = max(tracks, key=lambda key: len(tracks[key]))
    track = tracks[actor]
    first = min(track)
    records = records[first:]
    frames = frames[first:]
    masks = np.zeros(labels[first:].shape, dtype=bool)
    observations = [{} for _ in records]
    for index, (target, mask) in track.items():
        masks[index-first] = mask
        observations[index-first] = target
    return [('monster_live_frames', frames, masks),
            ('monster_frame_held', np.repeat(frames[:1], len(frames), axis=0),
             np.repeat(masks[:1], len(frames), axis=0))], dict(
                 scenario=info['scenario'], tracked_actor=actor, actor_name=track[first][0]['name'],
                 motion=motion_summary(masks, observations), frames_sha256=digest(capture),
                 labels_sha256=digest(annotation), frame_tics=[r['tic'] for r in records],
                 fov_degrees=[r['fov'] for r in records], actor_counts=[len(r['monsters']) for r in records])


def controlled_cases(background, steps):
    """Overlay a matte square on one recorded frame; never label it a monster."""
    with np.load(background, allow_pickle=False) as handle:
        frame = handle['camera_rgb'][0]
    height, width = frame.shape[:2]
    focal = width / (2 * np.tan(np.deg2rad(FOV / 2)))
    xx, yy = np.meshgrid(np.arange(width) - (width - 1) / 2, (height - 1) / 2 - np.arange(height))
    az = np.degrees(np.arctan2(-xx, focal))
    el = np.degrees(np.arctan2(yy, np.hypot(xx, focal)))
    base = np.repeat(frame[None], steps, axis=0)
    pairs = [('no_object', base, np.zeros((steps, height, width), dtype=bool))]
    for extent in SIZES:
        for direction in (-1, 1):
            track = direction * np.linspace(-20, 20, steps)
            masks = (abs(az[None] - track[:, None, None]) <= extent / 2) & (abs(el[None]) <= extent / 2)
            frames = base.copy()
            frames[masks] = (30, 30, 30)
            tag = f'{extent}deg_{"left" if direction > 0 else "right"}'
            pairs.append((f'{tag}_moves', frames, masks))
            pairs.append((f'{tag}_held', np.repeat(frames[:1], steps, axis=0), np.repeat(masks[:1], steps, axis=0)))
    return pairs, dict(background_sha256=digest(background), fov_degrees=[FOV] * steps,
                       source='recorded Doom room, synthetic square overlay')


def retina(net, pairs, fov):
    rgb_inputs, visible, hits, touches, bearings = [], [], [], [], []
    for name, frames, masks in pairs:
        rgb_case, mask_case, hit_case, touch_case, bearing_case = [], [], [], [], []
        for i, (frame, silhouette) in enumerate(zip(frames, masks, strict=True)):
            angle = fov[0] if name == 'monster_frame_held' else fov[i]
            camera = np.array([0, 0, 0, 0, 0, angle], dtype=float)
            rgb, mask = arena.project_views(net.directions, [(frame, camera)], 0)
            mask_image = np.repeat(np.uint8(silhouette[:, :, None]) * 255, 3, axis=2)
            occupancy, _ = arena.project_views(net.directions, [(mask_image, camera)], 0)
            rgb_case.append(rgb)
            mask_case.append(mask)
            hit_case.append(np.count_nonzero(mask & (occupancy[:, 0] >= 0.5)))
            touch_case.append(np.count_nonzero(mask & (occupancy[:, 0] > 0)))
            pixels = np.nonzero(silhouette)[1]
            focal = frame.shape[1] / (2 * np.tan(np.deg2rad(angle / 2)))
            bearing_case.append(np.degrees(np.arctan(((frame.shape[1] - 1) / 2 - pixels.mean()) / focal))
                                if pixels.size else np.nan)
        rgb_inputs.append(rgb_case)
        visible.append(mask_case)
        hits.append(hit_case)
        touches.append(touch_case)
        bearings.append(bearing_case)
    return np.asarray(rgb_inputs), np.asarray(visible), np.asarray(hits), np.asarray(touches), np.asarray(bearings)


def analyze(output, pairs, metadata, source):
    net = ColourConnectome()
    runtime = GradedT4T5Runtime(net)
    graph, manifest = read_graph(DEFAULT_ROOT)
    kinds = np.asarray(manifest['strings']['type'])[graph['neuron_type']]
    groups = {name: np.flatnonzero(kinds == name) for name in CELL_TYPES}
    if any(not len(indices) for indices in groups.values()):
        raise ValueError('Expected visual cell type missing')
    rgb, visible, hits, touches, bearings = retina(net, pairs, metadata['fov_degrees'])
    raw, turn_signal = [], []
    indices = runtime.base.indices
    for start in range(0, len(pairs), 5):
        x = rgb[start:start+5].transpose(1, 0, 2, 3)
        masks = visible[start:start+5].transpose(1, 0, 2)
        batch = x.shape[1]
        main = net.state(batch)
        graded = np.repeat(runtime.grey, batch, axis=1)
        neutral = runtime.grey.copy()
        trace, turn_trace = [], []
        for frame, mask in zip(x, masks, strict=True):
            graded = runtime._advance(graded, contrast_input(frame, mask))
            neutral = runtime._advance(neutral, np.full((1, frame.shape[1]), 0.5, np.float32))
            proxy = np.clip((np.maximum(graded[runtime.gidx], 0) - np.maximum(neutral[runtime.gidx], 0)) * runtime.scale, -1, 1)
            main = advance_main(net, main, proxy, net.drive(frame, visible=mask), runtime.ridx)
            sampled = [main[indices] for indices in groups.values()]
            trace.append(np.stack([np.sqrt(np.mean(values**2, axis=0)) for values in sampled], axis=1))
            turn_trace.append(main[indices['right']].sum(axis=0) - main[indices['left']].sum(axis=0))
        raw.extend(np.asarray(trace).transpose(1, 0, 2))
        turn_signal.extend(np.asarray(turn_trace).T)
        print('Analyzed', min(start + 5, len(pairs)), '/', len(pairs), flush=True)
    raw = np.asarray(raw)
    turn_signal = np.asarray(turn_signal)
    lines = []
    for i, (name, frames, masks) in enumerate(pairs):
        pixel_counts = masks.sum((1, 2))
        shown = pixel_counts > 0
        hit = hits[i][shown]
        touch = touches[i][shown]
        off_center = shown & (abs(bearings[i]) >= 5) & (hits[i] > 0)
        agreement = (-turn_signal[i, off_center] * bearings[i, off_center]) > 0
        summary = dict(case=name, pixel_visible_frames=int(shown.sum()), median_target_pixels=float(np.median(pixel_counts)),
                       median_target_columns=float(np.median(hit)) if hit.size else None,
                       frames_with_pixels_but_no_column=int(np.sum(hit == 0)),
                       median_columns_touching_target=float(np.median(touch)) if touch.size else None,
                       frames_with_pixels_but_no_partial_column=int(np.sum(touch == 0)),
                       dna02_sign_agrees_with_target_side=int(agreement.sum()), scored_side_frames=int(off_center.sum()),
                       activity_rms={key: float(value) for key, value in zip(groups, raw[i, 4:].mean(axis=0), strict=True)})
        lines.append(summary)
    for index, row in enumerate(lines):
        peer = next((i for i, other in enumerate(lines) if other['case'] == row['case'].removesuffix('_moves') + '_held'), None)
        if peer is None and row['case'] == 'monster_live_frames':
            peer = 1
        if peer is not None:
            row['mean_absolute_rms_difference_from_held'] = dict(zip(groups,
                np.abs(raw[index, 4:] - raw[peer, 4:]).mean(axis=0).astype(float).tolist(), strict=True))
    np.savez_compressed(output / 'retina_and_activity.npz', rgb=rgb, visible=visible, occupied_columns=hits,
                        columns_touching_target=touches,
                        group_activity_rms=raw, dna02_right_minus_left=turn_signal, target_bearing_deg=bearings,
                        groups=np.array(list(groups)), cases=np.array([p[0] for p in pairs]))
    return dict(source=source, learning_steps=0, model='graded visual inputs and fixed connectome',
                visibility='single fixed camera; label masks are used only for coverage measurements',
                target_column_thresholds={'occupied': '>=50% silhouette contribution', 'touching': '>0% silhouette contribution'},
                neural_activity='cell group RMS of modeled continuous states, not a recognition score',
                metadata=metadata, cases=lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', choices=('doom', 'replay', 'controlled'), default='doom')
    parser.add_argument('--capture-dir', type=Path, help='For replay, directory with saved Doom frames and annotations')
    parser.add_argument('--scenario', choices=('defend_the_center', 'basic'), default='defend_the_center')
    parser.add_argument('--frames', type=int, default=24)
    parser.add_argument('--background', type=Path, default=RECORDED_BACKGROUND)
    args = parser.parse_args(argv)
    if args.frames < 12:
        parser.error('At least 12 frames are needed')
    if (args.source == 'replay') != (args.capture_dir is not None):
        parser.error('--capture-dir is required for --source replay and unavailable otherwise')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if args.source == 'doom':
            pairs, info = capture_doom(args.output, args.scenario, args.frames)
        elif args.source == 'replay':
            pairs, info = replay_doom(args.capture_dir)
        else:
            pairs, info = controlled_cases(args.background, args.frames)
        report = analyze(args.output, pairs, info, args.source)
        write_json(args.output / 'report.json', {'status': 'COMPLETE', **report})
    except Exception as exc:
        write_json(args.output / 'report.json', dict(status='BLOCKED_OR_FAILED', source=args.source, error=str(exc)))
        raise


if __name__ == '__main__':
    main()
