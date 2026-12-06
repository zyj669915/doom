"""Collect all declared E2 populations together and run the locked turn protocol."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-12-02-gameplay-r7'))
from settings import R5
from arena import Arena, cases, make_map, wrap_angle
from backend import load_r5
from flycns.compiled import read_compiled
from flycns.dynamics.hybrid import LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from full_e2 import HybridDouble, labels
from full_e2_closed import LiveE2
from game import write_gif
from game_experiment import FrameEncoder

P = json.loads((HERE/'protocol.json').read_text())


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


class Setup:
    def __init__(self):
        torch.set_default_dtype(torch.float64)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        graph = read_compiled(R5/'compiled', verify=True)
        network = build_hybrid(graph, build_optic_lobe(graph, load_ensemble(), model=0), LIFParams(), bridge_gain_hz=100)
        self.graph, self.network = graph, network
        self.groups = labels(graph, network)
        cell = np.asarray(graph.strings['type'])[graph['neuron_type'][network.spiking_neuron]]
        for name in P['additional_annotation_groups']:
            self.groups[name] = np.flatnonzero(np.char.startswith(cell, name))
        self.units = np.unique(np.concatenate(list(self.groups.values())))
        self.bodies = graph['neuron_body_id'][network.spiking_neuron[self.units]]
        self.cell = cell[self.units]
        self.indices = {name:np.searchsorted(self.units, unit) for name,unit in self.groups.items()}
        self.device_units = torch.as_tensor(self.units, device='cuda')
        self.specific_units = np.unique(np.concatenate([self.groups[name] for name in ('DNa02','DNp20','DNpe017','MN9')]))
        self.device_specific = torch.as_tensor(self.specific_units, device='cuda')
        _, _, eyes, _, _, _ = load_r5(R5)
        self.encoder = FrameEncoder(eyes)
        sim = HybridDouble(network)
        self.brain = LiveE2(network, sim, sim.source.grey(P['gray_baseline_seconds'], .5))

    def observation(self, frame):
        intensity = self.encoder(frame) if frame.ndim == 3 else frame
        count = self.brain.observe(intensity, self.device_units).reshape(4,-1)
        return count, intensity

    def parity(self, stimulus):
        self.brain.reset()
        result,_ = self.observation(stimulus)
        count = result.cpu().numpy()
        differences = {}
        with np.load('/root/doom-r7/runs/full_e2/action_readouts.npz') as history:
            for group in ('VP','DN','DNa02','DNp20','VNC'):
                expected = history[f'fp64_{group}'][0]
                actual = count[:,self.indices[group]].ravel()
                differences[group] = int(np.count_nonzero(expected!=actual))
        self.brain.reset()
        return {'stage':'unchanged R7 LiveE2 against stored R7 reset trial counts', 'tics':1,
                'mismatched_unit_windows':differences,'pass':not any(differences.values())}


def bank(spec, prefix):
    base = cases(spec['seed'], ('static',), len(spec['angles']), prefix)
    return [replace(case, angle=angle, depth=(330+(i//2)*35), width=(40+(i//2)*6), background=(19+(i//2)*7))
            for i,(case, angle) in enumerate(zip(base,spec['angles'],strict=True))]


def command(estimate):
    if abs(estimate) <= P['turn_deadband_degrees']:
        return 0.
    limit = P['turn_angular_limit']
    return float(np.clip(-P['turn_error_to_command_gain']*estimate,-limit,limit))


def action_row(arena, action):
    before = arena.previous.copy()
    action = tuple(float(value) for value in action)
    _, reward, done, after = arena.step(action)
    return dict(tic=arena.tick, requested=list(action), actual=arena.game.get_last_action(),
                yaw_delta=wrap_angle(after['yaw']-before['yaw']), error_before=before['error_deg'],
                error_after=after['error_deg'], range_before=before['range'], range_after=after['range'],
                visible=before['visible'], shots=after['shots'], hits=after['hits'], reward=reward, done=done)


def collect(out, setup):
    with np.load('/root/doom-r7/runs/full_e2/stimuli.npz') as old:
        check = setup.parity(old['cases'][0])
        save_json(out/'parity.json',check)
        if not check['pass']:
            raise RuntimeError('Warm reset trial could not reproduce stored R7 FP64 counts')
    np.savez_compressed(out/'groups.npz',units=setup.units, body_ids=setup.bodies, cell_type=setup.cell,
                        specific_units=setup.specific_units, **setup.indices)
    clock = {'lif_dt_ms':setup.network.params.dt_ms,'graded_dt_s':setup.brain.sim.dt_graded,
             'steps_per_graded':setup.brain.sim.steps_per_graded,'network':setup.network.report}
    save_json(out/'clock.json',clock)
    script = [0,1,1,1,1,1,0,-1,-1,0,0,-1]
    translation = [-20,-20,0,0,0,24,24,24,24,0,0,-24]
    for split, spec in P['collection'].items():
        for case in bank(spec,split):
            arena = Arena(case, make_map(case,out/'wads'),out,0)
            try:
                setup.brain.reset()
                counts, frames, rows, state = [], [], [], []
                for i in range(P['collection_control_tics']):
                    black = i in P['collection_black_tics_zero_based']
                    image = arena.frame()
                    start = time.perf_counter()
                    value,intensity = setup.observation(np.zeros_like(image) if black else image)
                    counts.append(value.cpu().numpy().astype(np.uint16))
                    frames.append(intensity)
                    brain = setup.brain
                    state.append(torch.stack((brain.lif.v[setup.device_specific],brain.lif.g[setup.device_specific])).cpu().numpy())
                    elapsed = time.perf_counter()-start
                    row = action_row(arena,(-np.sign(case.angle)*6*script[i],translation[i],0.,0.))
                    row.update(black=black, stimulus_visible=row['visible'] and not black, neural_seconds=elapsed,
                               neural_ms=round(brain.lif.k*setup.network.params.dt_ms,6))
                    rows.append(row)
                    if row['done']:
                        break
                save_json(out/f'{case.name}.json',dict(case=asdict(case),split=split,rows=rows))
                np.savez_compressed(out/f'{case.name}.npz',counts=counts,intensity=frames,state=state)
                print(case.name,len(rows),flush=True)
            finally:
                arena.close()


def outcome(rows):
    errors = [abs(row['error_after']) for row in rows]
    reached = next((i+1 for i,e in enumerate(errors) if e<=P['turn_endpoint_degrees']),None)
    settled = next((i+1 for i,e in enumerate(errors) if e<=6 and i>=2 and max(errors[i-2:i+1])<=8), None)
    return {'n':len(rows),'initial':abs(rows[0]['error_before']),'final':errors[-1],
            'first_within_6':reached,'first_three_stable':settled,
            'success':len(errors)==P['control_tics'] and max(errors[-3:])<=8 and errors[-1]<=6}


def positive(out):
    episodes, actuator = [], []
    for case in bank(P['closed_primary'],'ideal'):
        wad = make_map(case,out/'wads')
        arena = Arena(case,wad,out,0)
        try:
            rows = [action_row(arena,(u,0.,0.,0.)) for u in (0.,1.,-1.,3.,-3.,6.,-6.,9.,-9.,0.)]
            for row in rows:
                row['case']=case.name
            actuator.extend(rows)
        finally:
            arena.close()
        arena = Arena(case,wad,out,0)
        try:
            rows = [action_row(arena,(command(arena.previous['error_deg']),0.,0.,0.)) for _ in range(30)]
            episodes.append(dict(case=asdict(case), rows=rows, **outcome(rows)))
        finally:
            arena.close()
    signs = all(r['requested'][0]*r['yaw_delta']<0 for r in actuator if r['requested'][0])
    residual = max(abs(r['yaw_delta']+np.clip(r['requested'][0],-6,6)) for r in actuator)
    result = dict(actuator=actuator, episodes=episodes, max_yaw_residual_degrees=residual,
                  pass_=bool(signs and residual<.03 and all(e['success'] for e in episodes)))
    save_json(out/'positive.json',result)
    if not result['pass_']:
        raise RuntimeError('Ideal actuator control failed')


def run_closed(out, setup, model_dir):
    from readout import predict_online
    positive(out)
    chosen = json.loads((model_dir/'readouts.json').read_text())['selected']
    if not chosen:
        save_json(out/'status.json',{'verdict':'NOT_RUN','reason':'No development-eligible population'})
        return
    for candidate in chosen:
        group, algorithm = candidate['group'], candidate['algorithm']
        model = dict(np.load(model_dir/f'{group}_{algorithm}.npz'))
        print('starting',group,algorithm,flush=True)
        primary = bank(P['closed_primary'],'primary')
        for suite in ('primary','extension'):
            if suite=='extension':
                if not all(w['live']['success'] and not w['black']['success'] and not w['ablated']['success'] for w in matched):
                    break
                primary = bank(P['closed_extension'],'extension')
            matched = []
            for case in primary:
                wad = make_map(case,out/'wads')
                detail = {}
                for arm in ('live','black','ablated'):
                    key = f'{group}_{algorithm}_{case.name}_{arm}'
                    arena = Arena(case,wad,out,0)
                    setup.brain.reset()
                    previous = None
                    frames, counts, rows = [], [], []
                    try:
                        with (out/f'{key}.jsonl').open('x',buffering=1) as journal:
                            for i in range(P['control_tics']):
                                image = arena.frame()
                                begin = time.perf_counter()
                                if arm=='ablated':
                                    estimate = float(model['intercept'])
                                else:
                                    source = np.zeros_like(image) if arm=='black' else image
                                    value,_ = setup.observation(source)
                                    raw = value[:,setup.indices[group]].cpu().numpy()
                                    estimate = predict_online(model,raw,previous)
                                    counts.append(raw.astype(np.uint16))
                                    previous = raw
                                elapsed = time.perf_counter()-begin
                                if i%3==0 and arm=='live':
                                    frames.append(image[::2,::2].copy())
                                row = action_row(arena,(command(estimate),0.,0.,0.))
                                row.update(neural_angle_estimate=estimate,neural_seconds=elapsed,
                                           neural_ms=round(setup.brain.lif.k*setup.network.params.dt_ms,6))
                                rows.append(row)
                                journal.write(json.dumps(row,allow_nan=False)+'\n')
                                if row['done']:
                                    break
                        detail[arm] = outcome(rows)
                        save_json(out/f'{key}.json',dict(case=asdict(case),algorithm=algorithm,group=group,arm=arm,**detail[arm]))
                        if counts:
                            np.savez_compressed(out/f'{key}.npz',counts=counts)
                        if frames:
                            write_gif(out/f'{key}.gif',frames)
                        print(key,detail[arm],flush=True)
                    finally:
                        arena.close()
                matched.append(detail)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('mode',choices=('collect','positive','closed'))
    cli.add_argument('out',type=Path)
    cli.add_argument('--models',type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.mode=='positive':
        positive(args.out)
    elif args.mode=='collect':
        collect(args.out,Setup())
    else:
        run_closed(args.out,Setup(),args.models)
