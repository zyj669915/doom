"""One E2 FP64 integration for all monitored populations and selected actual E/I edges."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-12-03-intrinsic-r8'))
from control import Setup, bank, action_row
from arena import Arena, make_map
from flycns.dynamics.lif import Drive
from game import pack, texture
from mapping import MOTOR, NAMES, save

P = json.loads((HERE/'protocol.json').read_text())
CONDITIONS = ('left','right','far_small','far_large','near_small','near_large','empty','black','flow')


def rendered_wad(case, where, apparent, empty=False):
    original = make_map(case,where/'base')
    data = original.read_bytes()
    magic,nlump,offset = struct.unpack_from('<4sii',data)
    assert magic in (b'PWAD',b'IWAD')
    lumps = []
    for i in range(nlump):
        start,count,key = struct.unpack_from('<ii8s',data,offset+i*16)
        name = key.rstrip(b'\0').decode('ascii')
        payload = data[start:start+count]
        if name=='TEXTMAP' and empty:
            original_lines = payload.decode().splitlines()
            lines = [line for line in original_lines if 'type=17101;' not in line]
            if len(original_lines)-len(lines)!=1:
                raise RuntimeError('target-removal control did not remove exactly one actor')
            payload = '\n'.join(lines).encode()
        if name=='BRVXA0':
            width,height = apparent
            payload = texture(width,height,case.shade,True)
        lumps.append((name,payload))
    out = where/f'{case.name}.wad'
    pack(lumps,out)
    return out


def configurations(split, seed):
    variation = seed//100%5
    depth_far = 417+variation*6
    depth_near = 255+variation*3
    background = (16,22,27,34,38)[variation]
    sign_angle = 16+variation*3
    dimensions = dict(far_small=(48,40),far_large=(69,59),near_small=(27,23),near_large=(39,33))
    base = bank({'seed':seed,'angles':[0]*len(CONDITIONS)},split)
    for i,(name,case) in enumerate(zip(CONDITIONS,base,strict=True)):
        depth = depth_far if name in ('left','right','empty','black','far_small','far_large') else depth_near
        if name=='flow':
            depth = 353+variation*5
        angle = -sign_angle if name=='left' else sign_angle if name=='right' else 0.
        case = replace(case,name=f'{split}_{name}',depth=depth,angle=angle,background=background,
                       shade=246-variation*9)
        yield name,case,dimensions.get(name,dimensions['far_small'])


class Monitor:
    def __init__(self, setup, anatomy):
        self.setup = setup
        self.brain = setup.brain
        self.net = setup.network
        self.sim = self.brain.sim
        inverse = np.full(setup.graph.n_neurons,-1,dtype=np.int64)
        inverse[self.net.spiking_neuron] = np.arange(self.net.n_spiking)
        self.inverse = inverse
        self.local = {k:inverse[v][inverse[v]>=0] for k,v in anatomy.items()}
        self.local['VP_R8'] = setup.groups['VP']
        self.count_units = np.unique(np.concatenate(list(self.local.values())))
        self.r9_units = np.unique(np.concatenate([x for k,x in self.local.items() if k!='VP_R8']))
        self.count_device = torch.as_tensor(self.count_units,device='cuda')
        self.r9_device = torch.as_tensor(self.r9_units,device='cuda')
        self.target = np.unique(np.concatenate([self.local[k] for k in MOTOR]+[self.local['path_relays']]))
        self.target_device = torch.as_tensor(self.target,device='cuda')
        # Existing CPU side LIF CSR is exactly the index ordering used by the solver.
        self.edges, self.pre, self.post = self.build_edges()
        self.event_source = torch.as_tensor(self.pre,device='cuda')
        self.event_target = torch.as_tensor(self.target,device='cuda')
        self.edge_pre = torch.as_tensor(np.searchsorted(self.pre,self.edges[:,0].astype(np.int64)),device='cuda')
        self.edge_target = torch.as_tensor(np.searchsorted(self.target,self.edges[:,1].astype(np.int64)),device='cuda')
        self.edge_weight = torch.as_tensor(self.edges[:,2].copy(),device='cuda')
        self.delay = self.net.params.delay_steps
        self.reset()

    def build_edges(self):
        from scipy.sparse import csr_matrix
        h = self.net
        weights = csr_matrix((h.lif_weights_mv,h.lif_indices,h.lif_indptr),shape=(h.n_spiking,h.n_spiking)).tocsc()
        records = []
        for post in self.target:
            start,end = weights.indptr[post:post+2]
            w = weights.data[start:end]
            pres = weights.indices[start:end]
            for sign in (1,-1):
                i = np.flatnonzero((w*sign)>0)
                chosen = i[np.argsort(-abs(w[i]),kind='stable')[:5]]
                records.extend((int(pres[j]),int(post),float(w[j])) for j in chosen)
        e = np.asarray(records,dtype=np.float64)
        return e,np.unique(e[:,0].astype(np.int64)),np.unique(e[:,1].astype(np.int64))

    def export_identity(self, out):
        local_to_body = self.setup.graph['neuron_body_id'][self.net.spiking_neuron]
        bodies = local_to_body[self.count_units]
        channels = {k:np.searchsorted(self.count_units,v) for k,v in self.local.items()}
        arrays = dict(count_units=self.count_units,body_ids=bodies,r9_units=self.r9_units,
                      voltage_count_columns=np.searchsorted(self.count_units,self.r9_units),
                      edge_source_body=local_to_body[self.edges[:,0].astype(int)],
                      edge_target_body=local_to_body[self.edges[:,1].astype(int)],
                      edge_weight_mv=self.edges[:,2],edge_lif_indices=self.edges[:,:2].astype(int),
                      ei_target_bodies=local_to_body[self.target],ei_target_units=self.target,
                      r9_types=self.setup.graph['neuron_type'][self.net.spiking_neuron[self.r9_units]])
        np.savez_compressed(out/'layout.npz',**arrays,**channels)

    def reset(self, block=()):
        self.brain.reset()
        block = np.asarray(block,dtype=np.int64)
        self.block = torch.as_tensor(block,device='cuda')
        if len(block):
            self.brain.lif = self.sim.lif.start(drive=Drive(silenced=block),seed=0)
        self.last_emission = torch.zeros((self.delay,len(self.pre)),device='cuda',dtype=torch.bool)

    def observe(self, frame):
        brain,sim = self.brain,self.sim
        n = sim.steps_per_graded*20
        fired_trace = torch.empty((n,len(self.pre)),device='cuda',dtype=torch.bool)
        receivable = torch.empty((n,len(self.target)),device='cuda',dtype=torch.bool)
        per_bin = torch.zeros((4,self.net.n_spiking),device='cuda')
        v, g, bridge = [], [], []
        t = 0
        for i in range(20):
            feedback = sim._feedback(brain.rate)/self.net.bridge_gain_hz
            brain.graded = sim.source.step(brain.graded,frame,feedback)
            injection = sim._bridge(sim._relu(brain.graded)-brain.baseline)*sim.dt_lif_s
            bridge.append(injection[self.target_device])
            for _ in range(sim.steps_per_graded):
                step = brain.lif.k
                fired = sim.lif.advance(brain.lif,injection)
                brain.lif.spikes.pop()
                brain.rate = sim._add_spikes(brain.rate*sim.decay,fired,1./sim.tau_filter_s)
                if self.block.numel():
                    brain.rate[self.block] = 0
                per_bin[i//5,fired] += 1
                emit = brain.lif.last[self.event_source]==step
                if self.block.numel():
                    emit = emit & ~brain.lif.mute[self.event_source]
                fired_trace[t] = emit
                receivable[t] = (step-brain.lif.last[self.event_target])>=brain.lif.refractory[self.event_target]
                t += 1
            if i%5==4:
                v.append(brain.lif.v[self.r9_device])
                g.append(brain.lif.g[self.r9_device])
        emissions = torch.cat((self.last_emission,fired_trace),0)
        eligible = emissions[:n,self.edge_pre]&receivable[:,self.edge_target]
        self.last_emission = emissions[n:].clone()
        event_count = eligible.reshape(4,-1,len(self.edges)).sum(1)
        weighted = event_count*self.edge_weight
        return dict(spikes=per_bin[:,self.count_device].cpu().numpy().astype(np.uint16),
                    voltage=torch.stack(v).cpu().numpy(),synaptic_g=torch.stack(g).cpu().numpy(),
                    sampled_arrivals=event_count.cpu().numpy().astype(np.uint16),
                    sampled_signed_mv=weighted.cpu().numpy(),bridge_net=torch.stack(bridge).cpu().numpy(),
                    neural_ms=round(brain.lif.k*self.net.params.dt_ms,6))


def compare_reference(monitor):
    with np.load('/root/doom-r7/runs/full_e2/stimuli.npz') as old:
        stimulus = old['cases'][0]
    monitor.reset()
    count = monitor.observe(stimulus)['spikes']
    with np.load('/root/doom-r7/runs/full_e2/action_readouts.npz') as old:
        errors = {k:int(np.count_nonzero(count[:,np.searchsorted(monitor.count_units,monitor.setup.groups[k])].ravel()!=old[f'fp64_{k}'][0]))
                  for k in ('VP','DN','DNa02','DNp20','VNC') if np.all(np.isin(monitor.setup.groups[k],monitor.count_units))}
    if any(errors.values()) or 'VP' not in errors:
        raise RuntimeError(f'Instrumented solver disagreed with the R7 FP64 stimulus {errors}')
    return errors


def record_episode(monitor, out, case, condition, apparent):
    wad = rendered_wad(case,out/'wads',apparent,empty=condition=='empty')
    arena = Arena(case,wad,out,0)
    monitor.reset()
    arrays, rows, optical = [], [], []
    try:
        n = P['dynamic_stimulus_tics'] if condition=='flow' else P['fixed_stimuli_tics']
        for i in range(n):
            frame = arena.frame()
            intensity = monitor.setup.encoder(np.zeros_like(frame) if condition=='black' else frame)
            before = time.perf_counter()
            observed = monitor.observe(intensity)
            elapsed = time.perf_counter()-before
            translation = (24. if i<6 else -24.) if condition=='flow' else 0.
            row = action_row(arena,(0.,translation,0.,0.))
            row.update(neural_ms=observed.pop('neural_ms'),neural_seconds=elapsed,
                       condition=condition,display_visible=bool(row['visible'] and condition!='black'))
            arrays.append(observed)
            optical.append(intensity)
            rows.append(row)
    finally:
        arena.close()
    if len(rows)!=n:
        raise RuntimeError('Incomplete acquisition episode')
    out_arrays = {k:np.stack([a[k] for a in arrays]) for k in arrays[0]}
    np.savez_compressed(out/f'{case.name}.npz',intensity=optical,**out_arrays)
    save(out/f'{case.name}.json',dict(case=asdict(case),condition=condition,dimensions=list(apparent),rows=rows))
    print(case.name,len(rows),round(sum(row['neural_seconds'] for row in rows),2),flush=True)


def main(out, mapping):
    out.mkdir(parents=True,exist_ok=False)
    anatomy = dict(np.load(mapping/'group_indices.npz'))
    monitor = Monitor(Setup(),anatomy)
    monitor.export_identity(out)
    errors = compare_reference(monitor)
    save(out/'instrumentation.json',{'same_R7_counts':errors,'lif_dt_ms':monitor.net.params.dt_ms,
         'refractory_step_exclusion':True,'delay_steps':monitor.delay,'traced_edges':len(monitor.edges),
         'warm_state':'Exactly the inherited 1 s graded state. Fresh V/G/refractory/delay/feedback state and seed at every trajectory start.'})
    for split,seed in P['trajectory_seeds'].items():
        for condition,case,apparent in configurations(split,seed):
            record_episode(monitor,out,case,condition,apparent)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('mapping',type=Path)
    p = parser.parse_args()
    main(p.output,p.mapping)
