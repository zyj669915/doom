"""Replay recorded ViZDoom retina frames to audit optomotor bias, without training."""
import argparse
import json
from pathlib import Path

import numpy as np

from hybrid_runtime import GradedT4T5Runtime
from r18_acceptance import (
    ColourConnectome, MODES, NEURAL_SUBSTEPS, VISUAL_BASELINE,
    digest, groups_for, named, write_json,
)


DT = 0.05
REFERENCE_TAU = 0.25  # seconds; one cycle of the 120 deg/s, 30 deg grating


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_trials(root):
    report = read_json(root / 'report.json')
    if report['status'] != 'COMPLETE_DATA_COLLECTION' or report['training_steps'] != 0:
        raise ValueError('Expected completed frozen R18 input recordings')
    trials = []
    for entry in report['trials']:
        tag = entry['path']
        if entry['model'] != 'graded-t4t5' or entry['mode'] != 'biological':
            continue
        direction = int(tag.split('_d', 1)[1].split('_', 1)[0])
        with np.load(root / tag / 'raw.npz', allow_pickle=False) as record:
            rgb, mask = record['input_rgb'], record['input_mask']
        trial = read_json(root / tag / 'report.json')
        expected = np.array([row['raw']['right'] - row['raw']['left'] for row in trial['rows']])
        trials.append((tag, direction, rgb, mask, expected))
    if len(trials) != 15:
        raise ValueError('Expected all 15 R18 scenes, including 3 stationary cases')
    return trials


def advance_main(net, state, proxy, drive, indices, silent=None):
    for _ in range(NEURAL_SUBSTEPS):
        state[indices] = proxy
        if silent is not None:
            state[silent] = 0
        state = (1 - net.alpha) * state + net.alpha * np.tanh(net.W @ state + drive)
    state[indices] = proxy
    if silent is not None:
        state[silent] = 0
    return state


def contrast_input(rgb, mask):
    luminance = 0.65 * rgb[:, :, 1] + 0.35 * rgb[:, :, 2]
    return np.where(mask, np.clip(0.5 + luminance - VISUAL_BASELINE, 0, 1), 0.5).astype(np.float32)


def turn_difference(h, slots):
    return h[slots['right']].sum(axis=0, dtype=np.float64) - h[slots['left']].sum(axis=0, dtype=np.float64)


def compute(net, runtime, groups, trials, *, isolate):
    rgb = np.stack([t[2] for t in trials], axis=1)
    mask = np.stack([t[3] for t in trials], axis=1)
    batch = len(trials)
    slots = {mode: named.resolve_mode(net, mode) for mode in MODES}
    observed_g = np.repeat(runtime.grey, batch, axis=1)
    reference_g = observed_g.copy()
    neutral_g = runtime.grey.copy()
    observation = net.state(batch)
    slow_reference = observation.copy()
    no_projection = observation.copy()
    no_t4t5 = observation.copy()
    blend = np.float32(-np.expm1(-DT / REFERENCE_TAU))
    previous_mask = mask[0].copy()
    smooth_rgb = rgb[0].copy()
    traces = {arm: {mode: [] for mode in MODES} for arm in ('observed', 'adaptive_reference', 'vp_silent', 't4t5_silent')}

    for frames, visible in zip(rgb, mask, strict=True):
        smooth_rgb += blend * (frames - smooth_rgb)
        smooth_rgb[~previous_mask | ~visible] = frames[~previous_mask | ~visible]
        previous_mask = visible
        observed_g = runtime._advance(observed_g, contrast_input(frames, visible))
        reference_g = runtime._advance(reference_g, contrast_input(smooth_rgb, visible))
        neutral_g = runtime._advance(neutral_g, np.full((1, frames.shape[1]), 0.5, np.float32))
        neutral_proxy = np.maximum(neutral_g[runtime.gidx], 0)

        def proxy(graded_state):
            return np.clip((np.maximum(graded_state[runtime.gidx], 0) - neutral_proxy) * runtime.scale, -1, 1)

        observed_proxy = proxy(observed_g)
        drive = net.drive(frames, visible=visible)
        observation = advance_main(net, observation, observed_proxy, drive, runtime.ridx)
        slow_reference = advance_main(net, slow_reference, proxy(reference_g), net.drive(smooth_rgb, visible=visible), runtime.ridx)
        if isolate:
            no_projection = advance_main(net, no_projection, observed_proxy, drive, runtime.ridx, silent=groups['VP'])
            no_t4t5 = advance_main(net, no_t4t5, np.zeros_like(observed_proxy), drive, runtime.ridx)
        for mode, cell_ids in slots.items():
            current = turn_difference(observation, cell_ids)
            traces['observed'][mode].append(current)
            traces['adaptive_reference'][mode].append(current - turn_difference(slow_reference, cell_ids))
            if isolate:
                traces['vp_silent'][mode].append(turn_difference(no_projection, cell_ids))
                traces['t4t5_silent'][mode].append(turn_difference(no_t4t5, cell_ids))

    return {arm: {mode: np.asarray(series).T for mode, series in readouts.items()}
            for arm, readouts in traces.items() if readouts['biological']}


def summarize(traces, trials, scales):
    result = {}
    for arm, readouts in traces.items():
        result[arm] = {}
        for mode, states in readouts.items():
            records = []
            for state, trial in zip(states, trials, strict=True):
                tag, direction = trial[:2]
                turn = np.clip(-state / scales[mode], -1, 1)
                records.append(dict(trial=tag, direction=direction, mean_raw=float(state.mean()),
                                    mean_command=float(turn.mean()), max_abs_command=float(np.abs(turn).max()),
                                    saturated_steps=int(np.sum(np.abs(turn) >= 1)),
                                    correct_command=bool(turn.mean() * direction > 0) if direction else None,
                                    raw=state.tolist()))
            result[arm][mode] = records
    return result


def main(optics, output):
    trials = load_trials(optics)
    net = ColourConnectome()
    runtime = GradedT4T5Runtime(net)
    groups = groups_for(net)
    calibration = read_json(named.HERE / 'data' / 'named_calibration_v2.json')
    scales = {mode: calibration['modes'][mode]['turn_scale'] for mode in MODES}
    collected = {}
    for start in range(0, len(trials), 5):
        block = compute(net, runtime, groups, trials[start:start + 5], isolate=True)
        for arm, readouts in block.items():
            for mode, values in readouts.items():
                collected.setdefault(arm, {}).setdefault(mode, []).append(values)
        print('Replayed', min(start + 5, len(trials)), 'of', len(trials), flush=True)
    traces = {arm: {mode: np.concatenate(values) for mode, values in readouts.items()}
              for arm, readouts in collected.items()}
    expected = np.stack([trial[4] for trial in trials])
    observed = traces['observed']['biological']
    np.testing.assert_allclose(observed, expected, atol=5e-9, rtol=1e-3)
    result = dict(scope='offline replay of actual R18 optic inputs, diagnostic turn commands only',
                  training_steps=0, timestep_s=DT, reference_tau_s=REFERENCE_TAU,
                  recorded_report_sha256=digest(optics / 'report.json'), audit_sha256=digest(__file__),
                  turn_scale=scales, normal_intact_replay_max_abs_error=float(np.abs(expected - observed).max()),
                  conditions=summarize(traces, trials, scales))
    write_json(output, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('optics', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new audit output file')
    main(args.optics, args.output)
