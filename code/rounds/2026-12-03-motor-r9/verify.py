"""Check all acquired windows and calculate effects without any further integration."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from acquire import CONDITIONS, P, HERE
from flycns.dynamics.hybrid import LIFParams
from mapping import GRAPH, read_compiled, save


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as dat:
        return hashlib.file_digest(dat,'sha256').hexdigest()


def motor_audit(runs,out):
    folder=runs/'acquire'
    physical=dict(np.load(folder/'layout.npz'))
    count_to_voltage={int(c):i for i,c in enumerate(physical['voltage_count_columns'])}
    names=('DNp09','DNg100','DNa01','DNa02','DNg13','DNp20','DNa03','MDN','DNpe017','MN9','LC10a','AOTU019','AOTU025',
           'DNp09_vnc_intrinsic','DNp09_vnc_motor','DNg100_vnc_intrinsic','DNg100_vnc_motor')
    result={name:{'windows':0,'spikes':0,'min_v':None,'max_v':None} for name in names}
    seeds=set()
    retinal_sizes,flow,legacy_mn9,ei={},{},{},{}
    for split in P['trajectory_seeds']:
        endpoint=folder/f'{split}_empty.npz'
        empty=np.load(endpoint)['intensity'][0]
        retinal_sizes[split]={}
        legacy_mn9[split]={}
        ei[split]={}
        for condition in CONDITIONS:
            path=folder/f'{split}_{condition}'
            cfg=read(path.with_suffix('.json'))
            n=P['dynamic_stimulus_tics'] if condition=='flow' else P['fixed_stimuli_tics']
            assert len(cfg['rows'])==n and cfg['case']['seed'] not in seeds
            seeds.add(cfg['case']['seed'])
            with np.load(path.with_suffix('.npz')) as z:
                assert len(z['spikes'])==n and np.isfinite(z['voltage']).all()
                np.testing.assert_array_equal(z['sampled_signed_mv'],z['sampled_arrivals']*physical['edge_weight_mv'])
                legacy_mn9[split][condition]=int((z['spikes'][:,:,physical['MN9']].sum((1,2))>0).sum())
                if condition in ('near_small','near_large','far_small','far_large'):
                    retinal_sizes[split][condition]=int(np.count_nonzero(abs(z['intensity'][0]-empty)>.08))
                if condition=='black':
                    assert np.count_nonzero(z['intensity'])==0
                if condition=='flow':
                    ranges=[r['range_before'] for r in cfg['rows']]+[cfg['rows'][-1]['range_after']]
                    assert min(ranges)<ranges[0] and ranges[-1]>min(ranges)
                    flow[split]=ranges
                for name,values in result.items():
                    pop=physical[name]
                    columns=[count_to_voltage[int(c)] for c in pop]
                    v=z['voltage'][:,:,columns]
                    values['windows']+=n
                    values['spikes']+=int(z['spikes'][:,:,pop].sum())
                    values['min_v']=float(v.min()) if values['min_v'] is None else min(values['min_v'],float(v.min()))
                    values['max_v']=float(v.max()) if values['max_v'] is None else max(values['max_v'],float(v.max()))
                ei[split][condition]={}
                for name in ('DNp09','DNg100','DNpe017','MN9'):
                    weights=physical['edge_weight_mv']
                    targeted=np.isin(physical['edge_target_body'],physical['body_ids'][physical[name]])
                    a=z['sampled_signed_mv']
                    ei[split][condition][name]={'sampled_positive_increment_mV':float(a[:,:,targeted&(weights>0)].sum()),
                                                'sampled_negative_increment_mV':float(a[:,:,targeted&(weights<0)].sum())}
    save(out/'observations.json',dict(candidates=result,retinal_size_proxy=retinal_sizes,flow_range=flow,
                                      mn9_any_spike=legacy_mn9,sampled_ei=ei,threshold_mV=LIFParams().v_th_mv,
                                      distinct_trajectories=len(seeds)))


def original_gate(runs,out):
    r8=Path('/root/doom-r8/runs')
    audit=read(runs/'audit/legacy_audit.json')
    for filename,expected in audit['sha256'].items():
        assert digest(Path(filename))==expected
    r8_artifact=read(r8/'verification/engineering_checks.json')
    graph_identity=digest(GRAPH/'manifest.json')
    assert graph_identity==r8_artifact['original_graph_manifest_sha256']
    graph=read_compiled(GRAPH,verify=True)
    assert graph.n_neurons==166700
    previous=HERE.parent/'2026-11-30-playability-r2'
    sys.path.insert(0,str(previous))
    from learning_infra import training_admission
    from training_gate_v2 import training_admission_v2
    sys.path.pop(0)
    current=read(runs/'screen/screen.json')
    assert all(not any(v['closed_loop_eligible'] for v in current['selected'][k]) for k in ('forward','attack'))
    evidence={k:dict(verified_neural_channel=False,independent=False,matched_controls_passed=False) for k in ('forward','attack','turn')}
    denial={}
    for name,gate in [('original',lambda:training_admission(evidence)),
                      ('hardened',lambda:training_admission_v2(evidence,'r9',digest(HERE/'protocol.json')))]:
        try:
            gate()
        except PermissionError as exc:
            denial[name]=str(exc)
    assert len(denial)==2
    save(out/'gate.json',{'status':'BLOCKED','denial':denial,'official_graph_manifest_sha256':graph_identity,
                          'r8_verified_inputs':len(audit['sha256']),'full_brain_learning_steps':0,
                          'learning_writeback_edges':0,'graph_release':read(GRAPH/'manifest.json')['release']})


def causal_checks(runs,out):
    stage=runs/'experiment_matched/causal'
    layout=dict(np.load(stage/'layout.npz'))
    plan=read(stage/'locked_plan.json')
    edge=np.flatnonzero((layout['edge_source_body']==plan['relay']['bodyId'])&
                       (layout['edge_target_body']==plan['terminal']['bodyId'])).item()
    summary={}
    for condition in plan['conditions']:
        counts={}
        for arm in ('intact','block_relay','sham'):
            with np.load(stage/f'{condition}_{arm}.npz') as z:
                counts[arm]=int(z['sampled_arrivals'][:,:,edge].sum())
        assert counts['block_relay']==0
        summary[condition]=counts
    event_total=sum(x['intact'] for x in summary.values())
    turn=read(runs/'experiment_matched/turn/turn_results.json')
    assert len(turn['arms'])==4 and all(x['tics']==30 for x in turn['arms'].values())
    save(out/'causal_checks.json',dict(delivered=summary,observed_intact_events=event_total,turned_live=turn['arms']))


def main(runs,out):
    out.mkdir(parents=True,exist_ok=False)
    motor_audit(runs,out)
    original_gate(runs,out)
    causal_checks(runs,out)
    print('R9 verification passed: acquisition, signed E/I, historical hashes, gate and causal journals',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('runs',type=Path)
    a.add_argument('out',type=Path)
    p=a.parse_args()
    main(p.runs,p.out)
