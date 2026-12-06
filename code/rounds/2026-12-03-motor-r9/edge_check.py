"""Single-edge follow-up of the same locked relay pathway using a temporary GPU copy."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from acquire import Setup
from experiment import CausalMonitor, lookup
from mapping import Map, save


def lif_edges(network,source):
    start,end=network.lif_indptr[source:source+2]
    offsets=np.arange(start,end)
    return offsets,network.lif_indices[offsets],network.lif_weights_mv[offsets]


def main(out, locked, mapping):
    out.mkdir(parents=True,exist_ok=False)
    setup=Setup()
    cns=Map(setup.graph)
    plan=json.loads((locked/'locked_plan.json').read_text())
    relay=lookup(cns,plan['relay']['bodyId'])
    terminal=lookup(cns,plan['terminal']['bodyId'])
    identities=dict(np.load(mapping/'group_indices.npz'))
    m={int(g):i for i,g in enumerate(setup.network.spiking_neuron)}
    r,t=m[relay],m[terminal]
    offsets,targets,weights=lif_edges(setup.network,r)
    index=np.flatnonzero(targets==t).item()
    anatomical=setup.network.spiking_neuron[targets]
    upstream, w=cns.neighbors(terminal,True)
    # Same presynaptic neuron, similar contact weight, no direct sham recipient input to the terminal.
    keep=(weights!=0)&(targets!=t)&~np.isin(anatomical,upstream)&(cns.sup[anatomical]=='cb_intrinsic')
    if not np.any(keep):
        save(out/'result.json',{'verdict':'BLOCKED','reason':'No topologically non-direct weight-matched sham target'})
        return
    candidates=np.flatnonzero(keep)
    j=int(candidates[np.argmin(abs(weights[candidates]-weights[index]))])
    monitor=CausalMonitor(setup,identities,[(r,t)])
    sim=setup.brain.sim
    edge=np.flatnonzero((monitor.edges[:,0]==r)&(monitor.edges[:,1]==t)).item()
    voltage_axis=np.searchsorted(monitor.r9_units,t)
    original=sim.lif.weights
    result={'path':{'from':cns.identity(relay),'to':cns.identity(terminal),'weight_mV':float(weights[index])},
            'sham':{'from':cns.identity(relay),'to':cns.identity(anatomical[j]),'weight_mV':float(weights[j])},
            'paired_stimuli':['far_small','far_large'],'original_weight_tensor_sha_not_changed':None,'conditions':{}}
    save(out/'locked_plan.json',result)
    with np.load(locked/'stimuli.npz') as stimuli:
        try:
            for condition in result['paired_stimuli']:
                window=stimuli[condition]
                v, details={},{}
                for arm,k in [('intact',None),('edge_block',index),('same_source_sham_edge',j)]:
                    sim.lif.weights=original if k is None else original.clone()
                    if k is not None:
                        sim.lif.weights[int(offsets[k])]=0
                    monitor.reset()
                    start=time.perf_counter()
                    data=[monitor.observe(frame) for frame in window]
                    vv=np.stack([d['voltage'][:,:,] for d in data])
                    v[arm]=vv[:,:,voltage_axis]
                    arrivals=np.stack([d['sampled_arrivals'] for d in data])
                    observed=arrivals[:,:,edge]
                    active_w=float(sim.lif.weights[int(offsets[index])])
                    details[arm]=dict(sampled_opportunities=int(observed.sum()),effective_selected_input_mV=float(observed.sum()*active_w),
                                      selected_weight_mV=active_w,seconds=time.perf_counter()-start)
                    np.savez_compressed(out/f'{condition}_{arm}.npz',terminal_voltage=v[arm],selected_edge_opportunities=observed,
                                        terminal_spikes=np.stack([d['spikes'][:,np.searchsorted(monitor.count_units,t)] for d in data]))
                diffs={k:float(np.sqrt(np.mean((x-v['intact'])**2))) for k,x in v.items() if k!='intact'}
                result['conditions'][condition]=dict(arms=details,rms_terminal_delta_mV=diffs)
                save(out/'result.json',result)
        finally:
            sim.lif.weights=original
    intact_values=sim.lif.weights[offsets[[index,j]].tolist()].cpu().numpy()
    result['original_weight_tensor_sha_not_changed']=bool(np.array_equal(intact_values,weights[[index,j]]))
    result['verdict']='PASS' if result['original_weight_tensor_sha_not_changed'] else 'FAIL'
    save(out/'result.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    a.add_argument('locked',type=Path)
    a.add_argument('mapping',type=Path)
    args=a.parse_args()
    main(args.out,args.locked,args.mapping)
