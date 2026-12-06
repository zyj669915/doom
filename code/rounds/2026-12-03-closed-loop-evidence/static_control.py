"""Feed the first visual frame throughout, while the engine still executes BCI actions."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'2026-12-03-frozen-descending-loop'))
from closed_loop import Arena, NeuralControls, P, READOUTS, Setup, bank, digest, dump, ids_for, make_map, reset_snapshot, wrap_angle, write_gif


def run(out):
    setup = Setup()
    units, codes = ids_for(setup)
    base = bank(P['closed_primary'], 'layout')[0]
    data = out/'trials'
    data.mkdir(exist_ok=False)
    for side, angle in zip(('minus', 'plus'), P['closed_primary']['angles'], strict=True):
        case = replace(base, name=f'pair1_{side}', angle=angle)
        key = f'{case.name}_static_input'
        arena = Arena(case, make_map(case, out/'wads'), data, lane=0)
        setup.brain.reset()
        initial = reset_snapshot(setup.brain)
        decoder = NeuralControls(READOUTS, mode='bci')
        frames, inputs = [], []
        try:
            sampled = arena.frame().copy()
            retinal = setup.encoder(sampled)
            sampled_hash, retinal_hash = digest(sampled), digest(retinal)
            with (data/f'{key}.jsonl').open('x', buffering=1) as log, torch.inference_mode():
                for step in range(P['control_tics']):
                    image = arena.frame()
                    before = arena.measure()
                    frames.append(image[::2, ::2].copy())
                    inputs.append(retinal.copy())
                    counts = setup.brain.observe(retinal,units).reshape(4,4).cpu().numpy().astype(np.int64)
                    spikes = counts.sum(0)
                    val = decoder.decode(spikes, P['neural_ms_per_control_tic']/1000)
                    command = [val['turn'], val['forward'], 0., float(val['attack'])]
                    arena.game.make_action(command, 1)
                    actual = arena.game.get_last_action()
                    after = arena.measure()
                    next_frame = arena.frame()
                    log.write(json.dumps(dict(tic=step+1, frame_sha256=digest(image), retina_source_sha256=sampled_hash,
                         retina_sha256=retinal_hash, spikes=spikes.tolist(), spikes_25ms=counts.tolist(), supplied_spikes=spikes.tolist(),
                         smoothed_hz=decoder.rates.tolist(), predicted=command, submitted=command, actual=list(actual),
                         before=dict(x=before['x'], y=before['y'], yaw=before['yaw'], ammo=before['ammo'], distance=before['range'], target_angle=before['error_deg']),
                         after=dict(x=after['x'], y=after['y'], yaw=after['yaw'], ammo=after['ammo'], distance=after['range'], target_angle=after['error_deg']),
                         yaw_delta=wrap_angle(after['yaw']-before['yaw']), move_delta=float(np.hypot(after['x']-before['x'],after['y']-before['y'])),
                         shots=int(before['ammo']-after['ammo']), next_frame_sha256=digest(next_frame) if next_frame is not None else None,
                         neural_ms=round(setup.brain.lif.k*setup.network.params.dt_ms,7)),allow_nan=False)+'\n')
                    if after['engine_done'] or after['dead']:
                        break
            if (frame := arena.frame()) is not None:
                frames.append(frame[::2, ::2].copy())
        finally:
            arena.close()
        np.savez_compressed(data/f'{key}_retina.npz', intensity=np.asarray(inputs))
        dump(data/f'{key}_reset.json', initial)
        dump(data/f'{key}_case.json', asdict(case))
        write_gif(data/f'{key}.gif',frames)
        if len(inputs) != P['control_tics']:
            raise RuntimeError(f'{key} has only {len(inputs)} control tics')
        print(key,len(inputs),'fixed sensory hash',retinal_hash,flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)
