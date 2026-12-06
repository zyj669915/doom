"""Paired synaptic output perturbation and a minimal frozen VP turn check."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from acquire import Arena, Monitor, P, Setup, action_row, bank, rendered_wad
from control import command,outcome
from mapping import Map, save
from readout import predict_online

CHOICE = {
    'relay_body':521527,'terminal_body':10045,
    'local_choice':'AOTU025→LAL073→DNg100 has exact structural support. LAL073 521527 naturally spiked in both development far scenes. DNg100 had a subthreshold range signal and a documented locomotor role.',
    'seed':83300,'ticks':6,'conditions':['far_small','far_large','near_small','black'],
    'selective_block':'LIF presynaptic output mute plus removal of the selected cell contribution to spiking-to-graded feedback. Intrinsic equations and observation remain enabled.',
    'effect_rule':'On both new far conditions, observe a delivered direct relay event in intact, zero on the blocked edge, and greater terminal RMS mV difference than sham. Near and black are contextual controls.',
}


def lookup(cns,body):
    return int(np.flatnonzero(cns.body==body).item())


def choose(cns,setup,acquired,directory):
    relay = lookup(cns,CHOICE['relay_body'])
    motor = lookup(cns,CHOICE['terminal_body'])
    group = dict(np.load(acquired/'layout.npz'))
    body_to_column = {int(b):i for i,b in enumerate(group['body_ids'])}
    conditions = ('far_small','far_large','near_small','near_large','empty','black')
    counts = np.stack([np.load(acquired/f'dev_{c}.npz')['spikes'].sum((0,1)) for c in conditions])
    index = {int(value):i for i,value in enumerate(setup.network.spiking_neuron)}
    parents,weights = cns.neighbors(motor,True)
    high_parents = parents[weights>=5]
    pool = setup.network.spiking_neuron
    keep = (pool!=relay)&(cns.sup[pool]==cns.sup[relay])&(cns.side[pool]==cns.side[relay])&(cns.sign[pool]==cns.sign[relay])
    pool = pool[keep]
    direct = np.asarray(cns.adj[pool][:,cns.groups['DNg100']].sum(1)).ravel()
    twohop = cns.adj[pool][:,high_parents].max(axis=1).toarray().ravel()
    pool = pool[(direct==0)&(twohop<5)]
    if not len(pool):
        raise RuntimeError('No same-side, signed sham without direct or strong two-hop contact')
    # Reuse the exact development frames once to observe all eligible shams simultaneously.
    # Keeping the relayed cell in the same acquisition provides its direct activity reference.
    cohort = np.r_[relay,pool]
    units = setup.device_units.new_tensor([index[int(cell)] for cell in cohort])
    observed = []
    for condition in conditions:
        setup.brain.reset()
        frames = np.load(acquired/f'dev_{condition}.npz')['intensity']
        episode = [setup.brain.observe(frame,units).reshape(4,-1).cpu().numpy() for frame in frames]
        observed.append(np.sum(episode,axis=(0,1)))
    activity = np.stack(observed)
    signature = activity[:,0]
    np.testing.assert_array_equal(signature,counts[:,body_to_column[int(cns.body[relay])]])
    losses=np.abs(activity[:,1:]-signature[:,None]).sum(0)
    choice=int(np.argmin(losses))
    sham,loss,sham_sig=int(pool[choice]),float(losses[choice]),activity[:,choice+1]
    np.savez_compressed(directory/'sham_match.npz',body_ids=cns.body[cohort],conditions=conditions,spike_counts=activity)
    pre,syn = cns.neighbors(relay,True)
    active_vp = []
    for i,w in zip(pre,syn,strict=True):
        b = int(cns.body[i])
        if cns.sup[i] not in ('visual_projection','visual_projection_tbc') or b not in body_to_column:
            continue
        activity = counts[:,body_to_column[b]][:2].sum()
        if activity:
            active_vp.append((int(w)*int(activity),int(i),int(w),int(activity)))
    active_vp.sort(reverse=True)
    source = active_vp[0][1] if active_vp else None
    relay_w = int(cns.adj[relay,motor])
    if not relay_w or relay not in index or motor not in index:
        raise RuntimeError('Causal route is not an actual signed LIF connection')
    plan = CHOICE|dict(relay=cns.identity(relay),terminal=cns.identity(motor),sham=cns.identity(sham),
                      source=cns.identity(source) if source is not None else None,
                      direct_contacts=relay_w,source_contacts=active_vp[0][2] if active_vp else 0,
                      dev_signature_conditions=conditions,dev_relay_spikes=signature.tolist(),dev_sham_spikes=sham_sig.tolist(),
                      sham_l1_count_mismatch=loss,sham_transmitter_sign_mismatch=False,sham_candidates=len(pool))
    return plan,index[relay],index[motor],index[sham],index.get(source),sham


class CausalMonitor(Monitor):
    def __init__(self,setup,anatomy,edges):
        self.extra = edges
        super().__init__(setup,anatomy)

    def build_edges(self):
        edges,_,_ = super().build_edges()
        h = self.net
        for source,target in self.extra:
            start,end=h.lif_indptr[source:source+2]
            match=np.flatnonzero(h.lif_indices[start:end]==target)
            assert len(match)==1
            weight=h.lif_weights_mv[start+match[0]]
            if not np.any((edges[:,0]==source)&(edges[:,1]==target)):
                edges=np.vstack((edges,[source,target,weight]))
        return edges,np.unique(edges[:,0].astype(int)),np.unique(edges[:,1].astype(int))


def captured_sequences(directory,setup):
    choices=[(419,51,43,20),(430,71,59,25),(260,27,23,20),(419,51,43,20)]
    scenes=bank({'seed':CHOICE['seed'],'angles':[0]*4},'causal')
    sequences={}; observation={}
    for key,case,(depth,w,h,bg) in zip(CHOICE['conditions'],scenes,choices,strict=True):
        case=replace(case,name=f'causal_{key}',depth=depth,background=bg)
        arena=Arena(case,rendered_wad(case,directory/'wads',(w,h)),directory,0)
        try:
            f=arena.frame()
            if key=='black':
                f=np.zeros_like(f)
            intensity=setup.encoder(f)
            sequences[key]=np.repeat(intensity[None],CHOICE['ticks'],axis=0)
            observation[key]=dict(case=asdict(case),initial=arena.previous,width=w,height=h,
                                  sha256=hashlib.sha256(sequences[key].tobytes()).hexdigest())
        finally:
            arena.close()
    np.savez_compressed(directory/'stimuli.npz',**sequences)
    save(directory/'stimulus_geometry.json',observation)
    return sequences


def causal(out,setup,anatomy,acquired):
    directory=out/'causal'
    directory.mkdir()
    cns=Map(setup.graph)
    plan,relay,motor,sham,source,sham_global=choose(cns,setup,acquired,directory)
    save(directory/'locked_plan.json',plan)
    extra=[(relay,motor)]+([(source,relay)] if source is not None else [])
    monitor=CausalMonitor(setup,anatomy|{'causal_sham':np.asarray([sham_global])},extra)
    monitor.export_identity(directory)
    edge=np.flatnonzero((monitor.edges[:,0]==relay)&(monitor.edges[:,1]==motor)).item()
    source_edge=np.flatnonzero((monitor.edges[:,0]==source)&(monitor.edges[:,1]==relay)).item() if source is not None else None
    print('locked causal',plan['relay']['bodyId'],plan['terminal']['bodyId'],plan['sham']['bodyId'],plan['source'],flush=True)
    winner={}
    for name,signal in captured_sequences(directory,setup).items():
        arms={}; voltage={}
        for kind,block in [('intact',()),('block_relay',(relay,)),('sham',(sham,))]:
            monitor.reset(block)
            start=time.perf_counter()
            records=[monitor.observe(frame) for frame in signal]
            values={k:np.stack([a[k] for a in records]) for k in records[0]}
            np.savez_compressed(directory/f'{name}_{kind}.npz',**values)
            vc=np.searchsorted(monitor.r9_units,motor)
            voltage[kind]=values['voltage'][:,:,vc]
            counts={k:int(values['spikes'][:,:,np.searchsorted(monitor.count_units,u)].sum())
                    for k,u in [('relay',relay),('sham',sham),('terminal',motor)]+([('source',source)] if source is not None else [])}
            arms[kind]=dict(routed_edge_delivered=int(values['sampled_arrivals'][:,:,edge].sum()),
                            routed_edge_signed_mV=float(values['sampled_signed_mv'][:,:,edge].sum()),
                            visual_edge_delivered=int(values['sampled_arrivals'][:,:,source_edge].sum()) if source_edge is not None else None,
                            counts=counts,max_terminal_v_mV=float(voltage[kind].max()),seconds=time.perf_counter()-start)
        diffs={k:float(np.sqrt(np.mean((v-voltage['intact'])**2))) for k,v in voltage.items() if k!='intact'}
        repeat=(arms['intact']['routed_edge_delivered']>0 and arms['block_relay']['routed_edge_delivered']==0 and
                diffs['block_relay']>max(diffs['sham'],.01))
        winner[name]=dict(arms=arms,rms_terminal_delta_mV=diffs,selective_effect=bool(repeat))
        save(directory/'causal_results.json',winner)
        print(name,winner[name],flush=True)
    return directory


def turn(out,setup,screen):
    directory=out/'turn'
    directory.mkdir()
    scored=json.loads((screen/'screen.json').read_text())
    inherited=scored['legacy']['R8_VP_turn']
    status={k:[x['model_file'] for x in v if x['closed_loop_eligible']] for k,v in scored['selected'].items()}
    if not (inherited['validation']['pass_'] and inherited['test']['pass_']):
        save(directory/'turn_results.json',{'verdict':'NOT_RUN','eligible':status})
        return
    model_path=Path('/root/doom-r8/runs/readout/VP_ridge.npz')
    model=dict(np.load(model_path))
    result={'inherited_vp_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),'other_offline_eligible':status,'arms':{}}
    units=setup.device_units.new_tensor(setup.groups['VP'])
    base=bank({'seed':83400,'angles':[-21,21]},'turn')
    trials=[(replace(base[0],name='turn_left',width=43,depth=372,background=23),'live'),
            (replace(base[1],name='turn_right',width=43,depth=372,background=23),'live'),
            (replace(base[0],name='turn_black',width=43,depth=372,background=23),'black'),
            (replace(base[0],name='turn_empty',width=43,depth=372,background=23),'empty')]
    for case,kind in trials:
        arena=Arena(case,rendered_wad(case,directory/'wads',(43,34),empty=kind=='empty'),directory,0)
        setup.brain.reset()
        rows=[]
        try:
            for i in range(P['game_control_tics']):
                frame=arena.frame()
                stimulus=setup.encoder(np.zeros_like(frame) if kind=='black' else frame)
                start=time.perf_counter()
                response=setup.brain.observe(stimulus,units).reshape(4,-1).cpu().numpy()
                angle=predict_online(model,response,None)
                row=action_row(arena,(command(angle),0.,0.,0.))
                row.update(estimated_angle=angle,neural_seconds=time.perf_counter()-start,neural_ms=(i+1)*100)
                rows.append(row)
        finally:
            arena.close()
        trial_result=dict(tics=len(rows),kind=kind,mean_abs_turn=float(np.mean([abs(r['requested'][0]) for r in rows])),
                          active_turn_tics=sum(r['requested'][0]!=0 for r in rows),
                          yaw_turn_total=float(sum(r['yaw_delta'] for r in rows)))
        if kind!='empty':
            trial_result.update(outcome(rows))
        save(directory/f'{case.name}.json',dict(case=asdict(case),rows=rows,result=trial_result))
        result['arms'][case.name]=trial_result
        save(directory/'turn_results.json',result)
        print(case.name,trial_result,flush=True)
    return directory


def run(out,mapping,acquired,screen):
    out.mkdir(parents=True,exist_ok=False)
    setup=Setup()
    anatomy=dict(np.load(mapping/'group_indices.npz'))
    causal(out,setup,anatomy,acquired)
    turn(out,setup,screen)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('mapping',type=Path)
    cli.add_argument('acquired',type=Path)
    cli.add_argument('screen',type=Path)
    args=cli.parse_args()
    run(args.out,args.mapping,args.acquired,args.screen)
