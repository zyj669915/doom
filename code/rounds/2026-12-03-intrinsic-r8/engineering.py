"""Independent MaleCNS-Engineering local graph. No complete-CNS weight write path."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from control import Arena, FrameEncoder, R5, action_row, bank, command, load_r5, make_map, outcome, save_json, write_gif
from flycns.compiled import read_compiled
from plasticity import Overlay
from readout import data_from, ridge

HERE = Path(__file__).resolve().parent
DEVICE = 'cuda'
P = json.loads((HERE/'engineering_protocol.json').read_text())


def actual_subgraph(graph, azimuth, elevation):
    with np.load(R5/'optic_lobe_r5_net.npz',allow_pickle=False) as data:
        neurons = data['neuron']
        candidates = data['input_neuron']
        columns = data['input_column']
        physical = (neurons[candidates]>=0)&~data['stand_in'][candidates]
        candidates,columns = neurons[candidates[physical]],columns[physical]
    layout = np.unique(candidates,return_index=True)[1]
    candidates,columns = candidates[layout],columns[layout]
    ptr,targets,contacts = [graph[k] for k in ('csr_indptr','csr_indices','csr_count')]
    signs = graph['neuron_sign']
    stored = (ptr[candidates+1]>ptr[candidates])&(signs[candidates]!=0)
    candidates,columns = candidates[stored],columns[stored]

    receptor_picks = []
    for angle in P['receptor_azimuth_grid']:
        distance = abs(azimuth[columns]-angle)+1.4*abs(elevation[columns])
        near = np.flatnonzero(abs(azimuth[columns]-angle)<P['receptor_max_azimuth_delta'])
        ranked = near[np.argsort(distance[near],kind='stable')][:P['receptors_per_azimuth']]
        receptor_picks.extend(ranked.tolist())
    sensors = np.asarray(list(dict.fromkeys(receptor_picks)),dtype=np.int64)
    graph_sensors,columns = candidates[sensors],columns[sensors]
    # Expand along real signed edges. Greedy round-robin keeps a few neighbors per seed.
    def expand(frontier, used, per_seed, cap):
        lists = []
        for unit in frontier:
            sl = slice(ptr[unit],ptr[unit+1])
            nbr,weight = targets[sl],contacts[sl]
            ordering = np.lexsort((nbr,-weight.astype(np.int64)))
            lists.append([int(j) for j in nbr[ordering] if int(j) not in used and signs[j]!=0][:per_seed])
        chosen = []
        for depth in range(per_seed):
            for sequence in lists:
                if depth<len(sequence) and sequence[depth] not in used:
                    chosen.append(sequence[depth])
                    used.add(sequence[depth])
                if len(chosen)>=cap:
                    return np.asarray(chosen,dtype=np.int64)
        return np.asarray(chosen,dtype=np.int64)

    seen = set(graph_sensors.tolist())
    first = expand(graph_sensors,seen,6,140)
    second = expand(first,seen,6,512-len(graph_sensors)-len(first))
    units = np.r_[graph_sensors,first,second].astype(np.int64)
    m = np.full(graph.n_neurons,-1,dtype=np.int64)
    m[units] = np.arange(len(units))
    src, dst, count = [], [], []
    for i,unit in enumerate(units):
        sl = slice(ptr[unit],ptr[unit+1])
        dest = m[targets[sl]]
        keep = (dest>=0)&(contacts[sl]>0)&(signs[unit]!=0)
        src.extend([i]*int(keep.sum()))
        dst.extend(dest[keep].tolist())
        count.extend(contacts[sl][keep].tolist())
    src,dst,count = map(np.asarray,(src,dst,count))
    sign = signs[units[src]]
    unnormalized = np.log1p(count)
    normalizer = np.maximum(4.,np.bincount(dst,weights=unnormalized,minlength=len(units)))
    base = .82*sign*unnormalized/normalizer[dst]
    if not len(base) or not np.any(azimuth[columns]<0) or not np.any(azimuth[columns]>0):
        raise RuntimeError('engineering subgraph lacks a mapped bilateral input')
    return dict(src=src,dst=dst,count=count,sign=sign,base=base,body=graph['neuron_body_id'][units],
                full_graph_index=units,sensor_columns=columns,sensor_azimuth=azimuth[columns])


class LocalGraph:
    def __init__(self, graph):
        self.n = len(graph['body'])
        self.sensor_columns = graph['sensor_columns']
        self.n_sensor = len(self.sensor_columns)
        self.source = torch.as_tensor(graph['src'],device=DEVICE)
        self.target = torch.as_tensor(graph['dst'],device=DEVICE)
        self.base = torch.as_tensor(graph['base'],device=DEVICE)
        self.reset()

    def reset(self):
        self.state = torch.zeros(self.n,dtype=self.base.dtype,device=DEVICE)

    def observe(self, intensity, weights, perturb=None):
        sensory = torch.zeros_like(self.state)
        optical = np.asarray(intensity)[self.sensor_columns]-.5
        sensory[:self.n_sensor] = torch.as_tensor(optical,device=DEVICE)
        state = .2*self.state+sensory
        for iteration in range(2):
            before = state
            message = torch.zeros_like(state).index_add_(0,self.target,before[self.source]*weights)
            local = .55*state+sensory+message
            if iteration==1 and perturb is not None:
                local = local+perturb
            state = torch.tanh(local)
        self.state = state
        return before,state


def calibration(model, episodes):
    recorded, before, labels = [], [], []
    for trial in episodes:
        model.reset()
        for frame,row in zip(trial['intensity'],trial['rows'],strict=True):
            prev,state = model.observe(frame,model.base)
            if row['stimulus_visible']:
                recorded.append(state.cpu().numpy())
                before.append(prev.cpu().numpy())
                labels.append(row['error_before'])
    recorded,before,labels = map(np.asarray,(recorded,before,labels))
    trained = ridge(recorded[:,model.n_sensor:],labels,'engineering_frozen')
    coefficient = np.r_[np.zeros(model.n_sensor),trained['weight']]
    center = np.r_[np.zeros(model.n_sensor),trained['center']]
    intercept = float(trained['intercept'])
    fit_mae = float(np.mean(abs((recorded-center)@coefficient+intercept-labels)))
    return center,coefficient,intercept,before,labels,fit_mae


def target_edges(graph, sensors, readout, before, angle):
    src,dst,w = graph['src'],graph['dst'],graph['base']
    local = (src>=sensors)&(dst>=sensors)
    influence = abs(readout[dst]*w)*before[:,src].std(0)
    ranking = np.lexsort((np.arange(len(src)),-influence))
    indices = ranking[local[ranking]&(influence[ranking]>0)][:P['max_plastic_edges']]
    slope = (angle-angle.mean())@before[:,src[indices]]
    direction = np.where(slope*readout[dst[indices]]*w[indices]>=0,1.,-1.)
    return indices,direction,influence[indices]


def array_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_readout(model, readout):
    center,coefficient,intercept = readout
    coef = torch.as_tensor(coefficient,device=DEVICE)
    offset = float(intercept-center@coefficient)
    return lambda state: float(state@coef+offset)


def game_bank(split):
    spec = P[split]
    return [replace(case,depth=spec['depths'][i//2],width=spec['widths'][i//2],background=spec['backgrounds'][i//2])
            for i,case in enumerate(bank(spec,split))]


def sensitivity(out, model, overlay, directions, episodes, decode):
    names = ('original','positive','negative')
    scale = P['sensitivity_gain_delta']
    dataset = []
    for name,d in zip(names,(0.,scale,-scale),strict=True):
        overlay.gain.copy_(1+d*torch.as_tensor(directions,device=DEVICE))
        values,signals = [],[]
        for episode in episodes:
            model.reset()
            for frame in episode['intensity']:
                _,state = model.observe(frame,overlay.effective())
                estimate = decode(state)
                values.append([estimate,command(estimate)])
                signals.append(state.cpu().numpy())
        dataset.append((np.asarray(values),np.asarray(signals)))
    overlay.gain.fill_(1.)
    np.savez_compressed(out/'sensitivity.npz',conditions=names,output=np.stack([x[0] for x in dataset]),
                        state=np.stack([x[1] for x in dataset]))
    controls = {}
    for key,(values,signals) in zip(names[1:],dataset[1:],strict=True):
        baseline,ref_state=dataset[0]
        controls[key] = dict(max_state_delta=float(abs(signals-ref_state).max()),
                             max_estimate_delta=float(abs(values[:,0]-baseline[:,0]).max()),
                             max_command_delta=float(abs(values[:,1]-baseline[:,1]).max()),
                             max_state_abs=float(abs(signals).max()), finite=bool(np.isfinite(signals).all()))
    passed = all(x['finite'] and x['max_state_delta']>1e-7 and x['max_command_delta']>1e-4 for x in controls.values())
    save_json(out/'sensitivity.json',{'verdict':'PASS' if passed else 'FAIL','conditions':controls,'gain_delta':scale})
    return passed


def game_episode(case, directory, model, overlay, encoder, decode, *, steps, train=False, reward_source=None,
                 episode_index=0, journal=None, gif=False):
    arena = Arena(case,make_map(case,directory/'wads'),directory,0)
    generator = torch.Generator(device=DEVICE).manual_seed(P['noise_seed']+episode_index)
    selection = overlay.selected
    post_targets = model.target[selection]
    perturbed_targets = post_targets.unique()
    model.reset()
    overlay.reset_trace()
    captured,rows, details = [],[],[]
    baseline = 0.
    actual_rewards = []
    try:
        for i in range(steps):
            frame = arena.frame()
            if gif and i%3==0:
                captured.append(frame[::2,::2].copy())
            noise = None
            if train:
                noise = torch.zeros_like(model.state)
                noise[perturbed_targets] = P['noise_sigma']*torch.randn(len(perturbed_targets),generator=generator,
                                                                       device=DEVICE,dtype=noise.dtype)
            previous_tick = arena.tick
            pre,state = model.observe(encoder(frame),overlay.effective(),noise)
            estimate = decode(state)
            row = action_row(arena,(command(estimate),0.,0.,0.))
            row['estimate'] = estimate
            row['state_rms'] = float(torch.mean(state.square()).sqrt())
            row['state_peak'] = float(state.abs().max())
            row['readout_step'] = previous_tick
            if train:
                if row['state_peak']>=.999 or not np.isfinite(estimate):
                    raise FloatingPointError('engineering local graph saturated or became nonfinite')
                local = (model.base[selection]*pre[model.source[selection]]*noise[post_targets]
                         / P['noise_sigma']**2)
                overlay.trace(local)
                reward = float(row['reward'])
                actual_rewards.append(reward)
                supplied = reward if reward_source is None else float(reward_source[i])
                modulation = supplied-baseline
                baseline = .85*baseline+.15*supplied
                update = i%P['reward_update_every']==P['reward_update_every']-1
                if update and journal!='frozen':
                    overlay.update(modulation)
                row.update(actual_reward=reward,supplied_reward=supplied,modulation=modulation,
                           eligibility_norm=float(overlay.eligibility.norm()), updated=bool(update and journal!='frozen'))
                details.append(torch.stack((local,overlay.eligibility,overlay.gain)).cpu().numpy())
            rows.append(row)
            if row['done']:
                break
    finally:
        arena.close()
    if captured:
        write_gif(directory/f'{case.name}.gif',captured)
    name = f'{journal}_{case.name}' if journal else case.name
    save_json(directory/f'{name}.json',dict(case=asdict(case),rows=rows))
    if details:
        np.savez_compressed(directory/f'{name}_learning.npz',local_eligibility_gain=details)
    return outcome(rows), actual_rewards


def main(out, collection):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    graph = read_compiled(R5/'compiled',verify=True)
    _,_,eyes,azimuth,elevation,_ = load_r5(R5)
    subgraph = actual_subgraph(graph,azimuth,elevation)
    np.savez_compressed(out/'local_graph.npz',**subgraph)
    model = LocalGraph(subgraph)
    episodes = data_from(collection)['dev']
    center,weight,intercept,pre,angles,fit_mae = calibration(model,episodes)
    indices,direction,scores = target_edges(subgraph,model.n_sensor,weight,pre,angles)
    np.savez_compressed(out/'plastic_edges.npz',indices=indices,pre_body=subgraph['body'][subgraph['src'][indices]],
                        post_body=subgraph['body'][subgraph['dst'][indices]],count=subgraph['count'][indices],
                        sign=subgraph['sign'][indices],base=subgraph['base'][indices],direction=direction,scores=scores)
    controller = out/'frozen_readout.npz'
    np.savez_compressed(controller,center=center,weight=weight,intercept=intercept,sensor_columns=model.sensor_columns)
    hashes = {p.name:array_digest(p) for p in (controller,HERE/'protocol.json',HERE/'engineering_protocol.json',Path(__file__),
              Path(sys.modules['control'].__file__),R5/'eye_directions.npz',
              HERE.parent/'2026-12-02-gameplay-r7'/'arena.py',HERE.parent/'2026-12-01-gpu-gameplay-r6'/'game_experiment.py')}
    out_hashes = out/'controller_sha256.json'
    save_json(out_hashes,hashes)
    decode = frozen_readout(model,(center,weight,intercept))
    overlay = Overlay(subgraph['base'],indices,device=DEVICE,lr=P['learning_rate'])
    if not sensitivity(out,model,overlay,direction,episodes,decode):
        save_json(out/'result.json',dict(verdict='NOT_RUN', reason='No predeclared action sensitivity'))
        return
    encoder = FrameEncoder(eyes)
    training = game_bank('training')
    test = game_bank('test')
    targets = model.target[overlay.selected]
    print('graph',len(subgraph['body']),len(subgraph['base']),len(indices),flush=True)
    original = out/'before.npz'
    overlay.save(original)
    results = {'nodes':len(subgraph['body']),'edges':len(subgraph['base']),'sensors':model.n_sensor,
               'plastic_edges':len(indices),'plastic_postsynaptic_nodes':int(targets.unique().numel()),'development_fit_mae':fit_mae,
               'controller_sha256':hashes,'arms':{},'training_started':True}
    donor = []
    for arm in ('before','aligned','frozen','shuffled'):
        directory = out/arm
        directory.mkdir()
        overlay.load(original)
        n_step = 0
        if arm!='before':
            training_dir = directory/'training'
            training_dir.mkdir()
            permuted = np.roll(np.concatenate(donor),P['shuffle_offset_steps']) if arm=='shuffled' else None
            for i,case in enumerate(training):
                steps = P['training_steps_per_episode']
                rewards = None if permuted is None else permuted[i*steps:(i+1)*steps]
                _,raw = game_episode(case,training_dir,model,overlay,encoder,decode,steps=steps,train=True,
                                     reward_source=rewards,episode_index=i,journal=arm)
                if len(raw)!=steps:
                    raise RuntimeError('training episode not equal to locked interaction budget')
                if arm=='aligned':
                    donor.append(raw)
                n_step += len(raw)
        overlay.save(directory/'checkpoint.npz')
        restored = Overlay(subgraph['base'],indices,device=DEVICE,lr=P['learning_rate'])
        restored.load(directory/'checkpoint.npz')
        assert torch.equal(overlay.effective(),restored.effective())
        assert torch.equal(overlay.effective().sign(),overlay.base.sign())
        changed = int((overlay.gain!=1).sum())
        if arm=='aligned' and not changed:
            save_json(out/'result.json',results|{'verdict':'FAIL','reason':'Aligned reward yielded zero weight updates'})
            return
        if arm=='frozen' and changed:
            raise RuntimeError('Frozen arm changed weights')
        evaluation = directory/'evaluation'
        evaluation.mkdir()
        score = [game_episode(case,evaluation,model,restored,encoder,decode,steps=30,gif=i==0)[0]
                 for i,case in enumerate(test)]
        info = dict(training_game_steps=n_step,changed_edges=changed,max_gain_change=float(abs(overlay.gain-1).max()),
                    max_effective_change=float(abs(overlay.effective()-overlay.base).max()),
                    success=int(sum(x['success'] for x in score)),n=len(score),
                    mean_final_angle=float(np.mean([x['final'] for x in score])),episodes=score,
                    readout_hash_after=array_digest(controller))
        assert info['readout_hash_after']==hashes[controller.name]
        results['arms'][arm] = info
        save_json(out/'result.json',results)
        print(arm,info,flush=True)
    aligned = results['arms']['aligned']
    references = [results['arms'][arm] for arm in ('frozen','shuffled')]
    passes = all(aligned['success']>r['success'] and aligned['mean_final_angle']<r['mean_final_angle'] for r in references)
    results['verdict'] = 'PASS' if passes else 'FAIL'
    results['comparison'] = 'aligned vs frozen and cyclic-shifted reward, fixed readout and independent game layouts'
    save_json(out/'result.json',results)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    cli.add_argument('collection',type=Path)
    args = cli.parse_args()
    main(args.output,args.collection)
