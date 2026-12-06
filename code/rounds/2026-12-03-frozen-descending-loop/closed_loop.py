"""Frozen four-cell Doomfly readout on the existing live R8 MaleCNS E2 backend."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from upstream_bci import NeuralControls

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-03-intrinsic-r8'))
from control import Arena, P, Setup, bank, make_map, wrap_angle, write_gif

READOUTS = [dict(index=0, body_id=10059, type='DNp20', side='R'),
            dict(index=1, body_id=10162, type='DNp20', side='L'),
            dict(index=2, body_id=10527, type='DNpe017', side='L'),
            dict(index=3, body_id=555871, type='DNpe017', side='R')]
ARMS = ('live', 'readout_zero', 'execution_zero')
CHANNELS = {'turn': 0, 'forward': 1, 'attack': 3}
ZERO = [0., 0., 0., 0.]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def reset_snapshot(brain):
    state = brain.lif
    full = {name: digest(getattr(state, name).cpu().numpy()) for name in
            ('v', 'g', 'last', 'refractory', 'adaptation', 'mute')}
    full.update(graded=digest(brain.graded.cpu().numpy()), baseline=digest(brain.baseline.cpu().numpy()),
                rate=digest(brain.rate.cpu().numpy()), seed=state.seed, k=state.k,
                pending=[digest(slot.cpu().numpy()) for slot in state.pending])
    return full


def ids_for(setup):
    graph, network = setup.graph, setup.network
    bodies = graph['neuron_body_id'][network.spiking_neuron]
    types = np.asarray(graph.strings['type'])[graph['neuron_type'][network.spiking_neuron]]
    sides = graph['neuron_side'][network.spiking_neuron]
    ids = np.asarray([np.flatnonzero(bodies == cell['body_id']).item() for cell in READOUTS])
    for row, idx in zip(READOUTS, ids, strict=True):
        if types[idx] != row['type']:
            raise RuntimeError(f'BodyId {row["body_id"]} has unexpected type {types[idx]}')
    if sides[ids[0]] != sides[ids[3]] or sides[ids[1]] != sides[ids[2]] or sides[ids[0]] == sides[ids[1]]:
        raise RuntimeError('Unexpected side codes for author cell IDs')
    return torch.as_tensor(ids, device='cuda'), sides[ids].tolist()


def trial(setup, units, case, wad, arm, directory):
    arena = Arena(case, wad, directory, lane=0)
    decoder = NeuralControls(READOUTS, mode='bci')
    brain = setup.brain
    brain.reset()
    initial = reset_snapshot(brain)
    rows, all_retina, frames = [], [], []
    key = f'{case.name}_{arm}'
    neural_seconds = P['neural_ms_per_control_tic']/1000
    try:
        with (directory/f'{key}.jsonl').open('x', buffering=1) as log, torch.inference_mode():
            for j in range(P['control_tics']):
                image = arena.frame()
                if image is None:
                    break
                before = arena.measure()
                image_hash = digest(image)
                if arm in ('live', 'execution_zero'):
                    frames.append(image[::2, ::2].copy())
                retina = setup.encoder(image)
                all_retina.append(retina.copy())
                start = time.perf_counter()
                counts = brain.observe(retina, units).reshape(4, len(READOUTS)).cpu().numpy()
                counts = counts.astype(np.int64)
                spikes = counts.sum(0)
                actual_neural_ms = round(brain.lif.k*setup.network.params.dt_ms, 7)
                if actual_neural_ms != (j+1)*P['neural_ms_per_control_tic']:
                    raise RuntimeError('Unexpected neural time or per-frame reset')
                supplied = np.zeros_like(spikes) if arm == 'readout_zero' else spikes
                output = decoder.decode(supplied, neural_seconds)
                predicted = [output['turn'], output['forward'], 0., float(output['attack'])]
                engine_command = ZERO if arm == 'execution_zero' else predicted
                arena.game.make_action(engine_command, 1)
                actual = arena.game.get_last_action()
                after = arena.measure()
                following_frame = arena.frame()
                row = dict(tic=j+1, frame_sha256=image_hash, retina_sha256=digest(retina),
                           spikes=spikes.tolist(), spikes_25ms=counts.tolist(), supplied_spikes=supplied.tolist(),
                           smoothed_hz=decoder.rates.tolist(), predicted=predicted, submitted=engine_command,
                           actual=list(actual), before=dict(x=before['x'], y=before['y'], yaw=before['yaw'], ammo=before['ammo'],
                                                            distance=before['range'], target_angle=before['error_deg']),
                           after=dict(x=after['x'], y=after['y'], yaw=after['yaw'], ammo=after['ammo'],
                                      distance=after['range'], target_angle=after['error_deg']),
                           yaw_delta=wrap_angle(after['yaw']-before['yaw']),
                           move_delta=float(np.hypot(after['x']-before['x'], after['y']-before['y'])),
                           shots=int(before['ammo']-after['ammo']),
                           next_frame_sha256=digest(following_frame) if following_frame is not None else None,
                           neural_ms=actual_neural_ms, tick_wall_s=time.perf_counter()-start)
                log.write(json.dumps(row, allow_nan=False)+'\n')
                rows.append(row)
                if after['engine_done'] or after['dead']:
                    break
            if frames and (frame := arena.frame()) is not None:
                frames.append(frame[::2, ::2].copy())
    finally:
        arena.close()
    np.savez_compressed(directory/f'{key}_retina.npz', intensity=np.asarray(all_retina))
    write_gif(directory/f'{key}.gif', frames)
    dump(directory/f'{key}_reset.json', initial)
    print(key, len(rows), 'spikes', np.sum([x['spikes'] for x in rows], axis=0).tolist(), flush=True)
    return rows, initial


def first_difference(left, right, key, lane=None):
    for a, b in zip(left, right):
        x, y = a[key], b[key]
        if lane is not None:
            x, y = x[lane], y[lane]
        if x != y:
            return a['tic']
    return None


def compare(results):
    live, blocked, held = [results[name][0] for name in ARMS]
    initials = [results[name][1] for name in ARMS]
    if not all(x == initials[0] for x in initials) or not all(len(x) == P['control_tics'] for x in (live, blocked, held)):
        raise RuntimeError('Mismatched initial neural states or incomplete control windows')
    if any(live[0][key] != rows[0][key] for rows in (blocked, held) for key in ('frame_sha256', 'retina_sha256', 'spikes', 'before')):
        raise RuntimeError('Matched branches do not start with identical game input and neural counts')
    if any(row['actual'] != ZERO for rows in (blocked, held) for row in rows) or any(row['predicted'] != ZERO for row in blocked):
        raise RuntimeError('Ablated command or actuator emitted a nonzero action')
    if any(first_difference(blocked, held, key) is not None for key in ('frame_sha256', 'retina_sha256', 'spikes', 'after')):
        raise RuntimeError('The two no-action arms do not preserve the same experience')
    executed = first_difference(live, held, 'actual')
    retina = first_difference(live, held, 'retina_sha256')
    spikes = first_difference(live, held, 'spikes')
    commands = first_difference(live, held, 'predicted')
    if retina is not None and (executed is None or executed >= retina):
        raise RuntimeError('Retinal inputs differ before the control intervention can act')
    if any(a['next_frame_sha256'] != b['frame_sha256'] for rows in (live, blocked, held) for a,b in zip(rows, rows[1:])):
        raise RuntimeError('The next frame produced by the engine was not the next sensory input')
    passes = (executed is not None and retina is not None and spikes is not None and commands is not None
              and executed < retina <= spikes <= commands)
    return dict(first_executed_difference=executed, first_retina_difference=retina, first_spikes_difference=spikes,
                first_predicted_difference=commands, feedback_verified=passes,
                candidate_equal_until_intervention=executed is not None and all(
                    a['predicted'] == b['predicted'] for a,b in zip(live[:executed],held[:executed])),
                per_channel={name: dict(live_nonzero_tics=sum(bool(row['actual'][lane]) for row in live),
                    live_engine_difference_tic=first_difference(live, held, 'actual', lane),
                    first_feedback_difference_tic=first_difference(live, held, 'predicted', lane))
                    for name, lane in CHANNELS.items()},
                actual_displacement=sum(row['move_delta'] for row in live), actual_ammo_spent=sum(row['shots'] for row in live))


def run(out):
    setup = Setup()
    initial_parity = setup.parity(np.load('/root/doom-r7/runs/full_e2/stimuli.npz')['cases'][0])
    if not initial_parity['pass']:
        raise RuntimeError('R8 E2 reference did not reproduce prior FP64 observation counts')
    units, sides = ids_for(setup)
    summary = dict(readout=READOUTS, graph_side_codes=sides, backend='R8 E2 FP64', parity=initial_parity,
                   neuro_ms_per_game_tic=P['neural_ms_per_control_tic'], game_tic_hz=P['game_tic_hz'], layouts={}, pairs={})
    data = out/'trials'
    data.mkdir(exist_ok=False)
    print('R8 FP64 parity verified. Running two mirror pairs with the original four-cell decoder.', flush=True)
    for j, field in enumerate(('closed_primary', 'closed_extension'), start=1):
        spec = P[field]
        base = bank(spec, 'layout')[0]
        pair = []
        for side, angle in zip(('minus','plus'), spec['angles'][:2], strict=True):
            case = replace(base, name=f'pair{j}_{side}', angle=angle)
            wad = make_map(case, out/'wads')
            results = {arm: trial(setup, units, case, wad, arm, data) for arm in ARMS}
            summary['layouts'][case.name] = dict(case=asdict(case), **compare(results))
            pair.append(results['live'][0])
            dump(out/'results.json', summary)
        a,b = pair
        if a[0]['retina_sha256'] == b[0]['retina_sha256']:
            raise RuntimeError('The two mirrored layouts map to an identical retinal input')
        summary['pairs'][f'pair{j}'] = dict(
            first_mirrored_spike_difference_tic=first_difference(a,b,'spikes'),
            first_mirrored_action_difference_tic={name: first_difference(a,b,'actual',lane)
                                                 for name,lane in CHANNELS.items()})
        dump(out/'results.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    run(parser.parse_args().out)
