"""Replay natural E2 input, then perform a single prespecified edge-target/sham comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from anatomy import save
from full_motor import MotorProbe,P

R9=Path('/root/doom-r9/runs/acquire')
CASES=('far_large','near_large','empty','black')


def load_input(split,case,sim):
    path=R9/f'{split}_{case}.npz'
    with np.load(path) as f:
        frame=f['intensity']
    return np.repeat(frame,20,axis=0),hashlib.sha256(frame.tobytes()).hexdigest()


def single_cell(positive,negative,bridge,dt_params):
    a,b,c=dt_params.decay()
    v=np.full(2,dt_params.v0_mv)
    g=np.zeros(2)
    potential=[]
    for j in range(len(positive)):
        v=dt_params.v0_mv+(v-dt_params.v0_mv)*a+g*c
        g=g*b+positive[j]+negative[j]+bridge[j]
        potential.append(v.copy())
    return np.asarray(potential)


def acquire(out,mapping):
    out.mkdir(parents=True,exist_ok=False)
    probe=MotorProbe(mapping,exact_inputs=True)
    inputs=probe.inputs
    np.savez_compressed(out/'input_identity.npz',body_ids=probe.data['body_ids'],
                        source_body_ids=probe.body_ids[inputs[:,0].astype(int)],
                        source_unique_body_ids=probe.body_ids[probe.sources],target_side=inputs[:,1].astype(int),
                        edge_weight_mV=inputs[:,2],source_lif=inputs[:,0].astype(int),delay_steps=probe.net.params.delay_steps)
    findings={}
    for split in ('dev','test'):
        findings[split]={}
        for case in CASES:
            signal,digest=load_input(split,case,probe.sim)
            started=time.perf_counter()
            result=probe.run(signal)
            pos,neg=result['signed_input'][:,:,0],result['signed_input'][:,:,1]
            baseline=single_cell(pos,neg,result['bridge'],probe.net.params)
            discrepancy=float(np.max(abs(baseline-result['voltage'])))
            if not result['free'].all() or discrepancy>1.e-6:
                raise RuntimeError(f'Natural event attribution failed {split}/{case}: {discrepancy}')
            np.savez_compressed(out/f'{split}_{case}.npz',**result)
            vg=probe.net.params.v_th_mv
            entry=dict(input_sha256=digest,neural_ms=int(round(len(result['voltage'])*probe.dt)),
                       max_voltage_mV=result['voltage'].max(0).tolist(),min_voltage_mV=result['voltage'].min(0).tolist(),
                       closest_threshold_margin_mV=(vg-result['voltage'].max(0)).tolist(),
                       positive_event_sum_mV=pos.sum(0).tolist(),negative_event_sum_mV=neg.sum(0).tolist(),
                       bridge_net_sum_mV=result['bridge'].sum(0).tolist(),reconstruct_max_error_mV=discrepancy,
                       runtime_s=time.perf_counter()-started)
            if split=='dev':
                entry['counterfactual_before_threshold_check']={
                     'omit_all_spiking_inhibition_max_mV':single_cell(pos,np.zeros_like(neg),result['bridge'],probe.net.params).max(0).tolist(),
                     'raise_existing_excitation_25pct_max_mV':single_cell(pos*1.25,neg,result['bridge'],probe.net.params).max(0).tolist(),
                     'threshold_shift_to_touch_mV':(vg-baseline.max(0)).tolist()}
            findings[split][case]=entry
            save(out/'input_results.json',findings)
            print(split,case,entry,flush=True)
    return out


def matching_edges(probe,calibration,out):
    score=np.zeros(len(probe.inputs))
    for case in CASES:
        score+=np.load(calibration/f'dev_{case}.npz')['edge_counts']*abs(probe.inputs[:,2])
    original=probe.net
    inputs=probe.inputs
    body=probe.body_ids
    selected=[]; sham=[]; plan=[]
    receiver_set=set(probe.dns.tolist())
    for axis in (0,1):
        pool=np.flatnonzero((inputs[:,1]==axis)&(inputs[:,2]<0))
        if not np.any(score[pool]>0):
            raise RuntimeError('No documented active inhibitory input')
        k=pool[np.argmax(score[pool])]
        source=int(inputs[k,0]); target=int(probe.dns[axis]); direct_weight=float(inputs[k,2])
        start,end=original.lif_indptr[source:source+2]
        to=original.lif_indices[start:end]
        w=original.lif_weights_mv[start:end]
        edge=start+np.flatnonzero(to==target).item()
        available=np.flatnonzero(~np.isin(to,list(receiver_set))&(w<0)&~np.isin(np.arange(start,end),sham))
        q=available[np.argmin(abs(w[available]-direct_weight))]
        selected.append(edge); sham.append(start+q)
        plan.append(dict(source=int(body[source]),recipient=int(body[target]),control_recipient=int(body[to[q]]),
                         weight_mV=direct_weight,control_weight_mV=float(w[q]),dev_absolute_delivered_mV=float(score[k]),
                         exact_input_index=int(k)))
    save(out/'locked_plan.json',{'arms':['intact','strongest_input_block','same_source_sham'],
                               'match':'For each maximal delivered inhibitory input, remove a distinct equal or nearest weight from the same presynaptic cell onto a non-DNg100 target.',
                               'edges':plan})
    if len(set(sham))!=len(selected):
        raise RuntimeError('Sham must remove the same count of distinct edges')
    return selected,sham,plan


def intervene(out,mapping,calibration,reuse_target=None):
    out.mkdir(parents=True,exist_ok=False)
    probe=MotorProbe(mapping,exact_inputs=True)
    target,control,plan=matching_edges(probe,calibration,out)
    inherited=None
    if reuse_target:
        previous=json.loads((reuse_target/'locked_plan.json').read_text())['edges']
        keys=('source','recipient','weight_mV','exact_input_index')
        assert all(a[k]==b[k] for a,b in zip(plan,previous,strict=True) for k in keys)
        inherited=json.loads((reuse_target/'perturbation_results.json').read_text())
    result_map={}
    intact=probe.sim.lif.weights
    try:
        for case in CASES:
            result_map[case]={}
            input,digest=load_input('test',case,probe.sim)
            b=dict(np.load(calibration/f'test_{case}.npz'))
            r=b['voltage']
            result_map[case]['intact']=dict(max_mV=r.max(0).tolist(),delta_rms_mV=[0,0],DNg100_spikes=[0,0])
            controls=[('strongest_input_block',target),('same_source_sham',control)]
            if inherited:
                assert inherited[case]['strongest_input_block']['stimulus_sha256']==digest
                result_map[case]['strongest_input_block']=inherited[case]['strongest_input_block']|{'raw_trace':str(reuse_target/f'{case}_strongest_input_block.npz')}
                controls=controls[1:]
            for kind,offsets in controls:
                probe.sim.lif.weights=intact.clone()
                probe.sim.lif.weights[offsets]=0.
                # The recording table follows the exact temporary output weights for this arm.
                physical=probe.inputs[:,2].copy()
                if kind=='strongest_input_block':
                    for a in plan:
                        probe.inputs[a['exact_input_index'],2]=0.
                try:
                    data=probe.run(input)
                finally:
                    probe.inputs[:,2]=physical
                selected_columns=probe.data['DNg100']
                counts=np.bincount(data['spike_unit'],minlength=len(probe.watched))[selected_columns]
                motors={k:int(np.isin(data['spike_unit'],probe.data[k]).sum()) for k in ('T1L_motor','T1R_motor')}
                result_map[case][kind]=dict(max_mV=data['voltage'].max(0).tolist(),
                    delta_rms_mV=np.sqrt(np.mean((data['voltage']-r)**2,axis=0)).tolist(),DNg100_spikes=counts.tolist(),
                    excitatory_input_sum_mV=data['signed_input'][:,:,0].sum(0).tolist(),
                    inhibitory_input_sum_mV=data['signed_input'][:,:,1].sum(0).tolist(),front_motor_spikes=motors,
                    stimulus_sha256=digest)
                np.savez_compressed(out/f'{case}_{kind}.npz',**data)
            save(out/'perturbation_results.json',result_map)
            print(case,result_map[case],flush=True)
    finally:
        probe.sim.lif.weights=intact
    assert torch.equal(probe.sim.lif.weights[target+control],intact[target+control])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('acquire','intervene'))
    p.add_argument('out',type=Path)
    p.add_argument('mapping',type=Path)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--reuse-target',type=Path)
    a=p.parse_args()
    if a.mode=='acquire':
        acquire(a.out,a.mapping)
    else:
        intervene(a.out,a.mapping,a.calibration,a.reuse_target)
