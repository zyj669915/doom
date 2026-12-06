"""Frozen VP comparisons and a neural-only target-presence confidence gate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from dataclasses import asdict,replace

import numpy as np

from anatomy import save
from full_motor import HERE,P,Setup
from control import command,outcome,action_row,bank
from game import write_gif
sys.path.insert(0,str(HERE.parent/'2026-12-03-motor-r9'))
from acquire import rendered_wad,Arena

R8=Path('/root/doom-r8/runs')
R9=Path('/root/doom-r9/runs')
T=('left','right','far_small','far_large','near_small','near_large','empty','black','flow')


def source(split,layout,groups):
    x,y,visible,phases,vnc=[],[],[],[],[]
    for name in T:
        p=R9/'acquire'/f'{split}_{name}'
        z=np.load(p.with_suffix('.npz'))['spikes']
        y_rows=json.loads(p.with_suffix('.json').read_text())['rows']
        x.extend(np.sqrt(z[:,:,layout['VP_R8']].reshape(len(z),-1)))
        left=z[:,:,groups[0]].sum((1,2))/len(groups[0]); right=z[:,:,groups[1]].sum((1,2))/len(groups[1])
        vnc.extend(right-left)
        for row in y_rows:
            y.append(float(row['error_before'] or 0))
            visible.append(row['display_visible'])
            phases.append(name)
    return dict(x=np.asarray(x),y=np.asarray(y),visible=np.asarray(visible),phases=np.asarray(phases),vnc=np.asarray(vnc))


def training_extra():
    matrices=[]; labels=[]
    for path in sorted((R8/'closed').glob('VP_ridge_*_*.npz')):
        phase=path.stem.rsplit('_',1)[-1]
        if phase not in ('live','black'):
            continue
        counts=np.load(path)['counts']
        matrices.append(np.sqrt(counts.reshape(len(counts),-1).astype(float)))
        labels.extend([phase=='live']*len(counts))
    return np.concatenate(matrices),np.asarray(labels)


def classifier(templates,values):
    mean=templates.mean(0)
    cm=templates-mean
    prop=float(values.mean())
    balanced=np.where(values,.5/prop,.5/(1.-prop))
    weights=np.sqrt(balanced)
    gram=cm*weights[:,None]
    kernel=gram@gram.T
    alpha=max(float(np.diag(kernel).mean())*.25,1.e-8)
    w=gram.T@np.linalg.solve(kernel+alpha*np.eye(len(values)),weights*(values-.5))
    return w,float(.5-mean@w)


def measure(pred,mask,d):
    angles=d['y']; vis=d['visible']; phases=d['phases']
    angles_est=np.asarray(pred)*mask
    u=np.asarray([command(float(x)) for x in angles_est])
    off=vis&(abs(angles)>=5)
    conf={}
    for name in ('black','empty'):
        chosen=phases==name
        conf[name]=dict(n=int(chosen.sum()),active=int(np.count_nonzero(u[chosen])),active_fraction=float(np.count_nonzero(u[chosen])/chosen.sum()),
                        mean_abs=float(abs(u[chosen]).mean()),net_command=float(u[chosen].sum()))
    direction=float((np.sign(angles_est[off])==np.sign(angles[off])).mean())
    success=all(m['active_fraction']<=P['turn']['max_background_active_fraction'] and m['mean_abs']<=P['turn']['background_conditions_max_mean_abs_command']
                for m in conf.values()) and direction>=P['turn']['target_direction_min']
    return dict(direction=direction,direction_n=int(off.sum()),angle_mae=float(abs(angles_est[vis]-angles[vis]).mean()),
                background=conf,pass_=bool(success),confidence_coverage=float(mask[vis].mean()))


def analysis(out):
    out.mkdir(parents=True,exist_ok=False)
    layout=dict(np.load(R9/'acquire/layout.npz'))
    mapping=json.loads((R9/'mapping/mapping.json').read_text())['groups']
    all_motor=mapping['DNp09_vnc_motor']+mapping['DNg100_vnc_motor']
    by_side=[np.flatnonzero(np.isin(layout['body_ids'],[r['bodyId'] for r in all_motor if r['side']==side])) for side in ('left','right')]
    bank_data={s:source(s,layout,by_side) for s in ('dev','validation','test')}
    dev=bank_data['dev']
    path=R8/'readout/VP_ridge.npz'
    model=dict(np.load(path))
    w=model['weight']
    base=float(model['intercept']-model['center']@w)
    offset=float(np.mean(dev['x'][~dev['visible']]@w+base))
    matrices,labels=training_extra()
    clf,b=classifier(np.vstack((dev['x'],matrices)),np.r_[dev['visible'],labels])
    train_scores=dev['x']@clf+b
    # The rejection threshold depends only on the R9 development null score distribution.
    values=np.unique(np.r_[train_scores,train_scores.max()+1.e-7])
    threshold=float(next((t for t in values if all((train_scores[dev['phases']==k]>=t).mean()<=.25 for k in ('black','empty'))),values[-1]))
    use=dev['visible']
    d=dev['vnc'][use]
    slope=float(d@dev['y'][use]/(d@d+1.))
    metrics={}
    for split,dat in bank_data.items():
        original=dat['x']@w+base
        always=np.ones(len(original),bool)
        confidence=dat['x']@clf+b
        predictions={'A_frozen_VP':(original,always),'B_background_centered':(original-offset,always),
                     'C_neural_rejection':(original,confidence>=threshold),
                     'D_VNC_difference':(dat['vnc']*slope,always)}
        metrics[split]={k:measure(v,g,dat) for k,(v,g) in predictions.items()}
        np.savez_compressed(out/f'{split}_predictions.npz',true_angle=dat['y'],condition=dat['phases'],confidence=confidence,
                            **{k:np.where(g,v,0) for k,(v,g) in predictions.items()})
    eligible=[k for k in ('A_frozen_VP','B_background_centered','C_neural_rejection','D_VNC_difference') if metrics['validation'][k]['pass_']]
    # Test never selects an alternate candidate. Ranking is on validation only.
    eligible.sort(key=lambda k:(-metrics['validation'][k]['direction'],sum(v['mean_abs'] for v in metrics['validation'][k]['background'].values()),k))
    winner=eligible[0] if eligible else None
    result=dict(metrics=metrics,selected_validation=winner,selected_for_live=winner if winner and metrics['test'][winner]['pass_'] else None,
                old_affine_intercept=base,mean_development_background_offset=offset,confidence_threshold=threshold,
                r8_readout_hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                r8_extra_dev_windows=len(labels),vnc_body_ids=[layout['body_ids'][x].tolist() for x in by_side])
    save(out/'offline_turn.json',result)
    np.savez_compressed(out/'frozen_turn_models.npz',vp_weight=w,vp_intercept=base,offset=offset,
                        confidence_weight=clf,confidence_intercept=b,threshold=threshold,vnc_slope=slope)
    print({k:{n:z[n] for n in ('direction','background','pass_')} for k,z in metrics['test'].items()},'winner',result['selected_for_live'],flush=True)


def runtime(out,calibration):
    selected=json.loads((calibration/'offline_turn.json').read_text())['selected_for_live']
    out.mkdir(parents=True,exist_ok=False)
    if selected not in ('A_frozen_VP','B_background_centered','C_neural_rejection'):
        save(out/'live_results.json',{'status':'NOT_RUN','offline_selection':selected,'reason':'No VP readout passed both held trajectory gates'})
        return
    m=dict(np.load(calibration/'frozen_turn_models.npz'))
    setup=Setup()
    units=setup.device_units.new_tensor(setup.groups['VP'])
    base=bank({'seed':84110,'angles':[-19,19,0,0]},'turn_r10')
    result={}
    for case,kind in zip(base,('left','right','empty','black'),strict=True):
        case=replace(case,name=f'R10_{kind}',depth=369,width=44,background=25)
        wad=rendered_wad(case,out/'wads',(44,36),empty=kind=='empty')
        arena=Arena(case,wad,out,0)
        setup.brain.reset()
        rows=[]; frames=[]
        try:
            for i in range(30):
                frame=arena.frame()
                # The experiment masks the stimulus on the black trial; inference sees only spikes.
                retinal=np.zeros_like(frame) if kind=='black' else frame
                x=np.sqrt(setup.brain.observe(setup.encoder(retinal),units).cpu().numpy())
                raw=float(x@m['vp_weight']+m['vp_intercept'])
                confidence=float(x@m['confidence_weight']+m['confidence_intercept'])
                estimate=raw
                if selected=='B_background_centered':
                    estimate-=float(m['offset'])
                if selected=='C_neural_rejection' and confidence<float(m['threshold']):
                    estimate=0.
                row=action_row(arena,(command(estimate),0.,0.,0.))
                row.update(estimated_angle=estimate,baseline_estimate=raw,neural_confidence=confidence,neural_ms=(i+1)*100)
                rows.append(row)
                if i%3==0:
                    frames.append(retinal[::2,::2].copy())
        finally:
            arena.close()
        result[kind]=dict(tics=30,active=sum(r['requested'][0]!=0 for r in rows),
                          mean_abs=float(np.mean([abs(r['requested'][0]) for r in rows])),
                          net_yaw=float(sum(r['yaw_delta'] for r in rows)))
        if kind in ('left','right'):
            result[kind].update(outcome(rows))
        save(out/f'{kind}.json',{'case':asdict(case),'rows':rows,'summary':result[kind]})
        write_gif(out/f'{kind}.gif',frames)
        save(out/'live_results.json',{'status':'RUN','selected':selected,'outcomes':result})
        print(kind,result[kind],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('analysis','runtime')); p.add_argument('out',type=Path)
    p.add_argument('--calibration',type=Path)
    a=p.parse_args()
    if a.mode=='analysis':
        analysis(a.out)
    else:
        runtime(a.out,a.calibration)
