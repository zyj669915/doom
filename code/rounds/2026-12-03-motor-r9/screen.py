"""Trajectory-disjoint, neural-only linear screen and inherited readout replay."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from acquire import CONDITIONS, P, HERE
from flycns.dynamics.hybrid import LIFParams
from mapping import save
from readout import predict_online

R8 = Path('/root/doom-r8/runs')
MOTION = {'turn':('DNa01','DNa02','DNg13','DNp20','DNa03','LC10a','AOTU019','AOTU025','VP_R8'),
          'forward':('DNpe017','DNp09','DNg100','DNa01','DNg100_vnc_intrinsic','DNg100_vnc_motor',
                     'DNp09_vnc_intrinsic','DNp09_vnc_motor','MDN'),
          'attack':('MN9','DNa02','DNg13','DNp20','DNa01','AOTU019','AOTU025','LC10a')}
MODES = ('single_spike','pooled_linear','ridge_spike','ridge_history','ridge_voltage')
REST = float(LIFParams().v0_mv)


def load(split, directory):
    episodes = []
    for condition in CONDITIONS:
        stem = directory/f'{split}_{condition}'
        rows = json.loads(stem.with_suffix('.json').read_text())['rows']
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as x:
            episodes.append((rows,x['spikes'],x['voltage']))
    return episodes


def data(rows):
    c = np.asarray([r['condition'] for r in rows])
    distance = np.asarray([r['range_before'] if r['range_before'] is not None else -1. for r in rows])
    angle = np.asarray([r['error_before'] if r['error_before'] is not None else 0. for r in rows])
    vis = np.asarray([r['display_visible'] for r in rows])
    f = vis & (distance>=P['forward_range_min']) & (abs(angle)<=P['forward_bearing_max'])
    a = vis & (distance<=P['attack_range_max']) & (abs(angle)<=P['attack_bearing_max'])
    assert not np.any(f&a)
    return c,distance,angle,vis,f,a


def raw(episode, columns, vcols):
    rows,count,voltage = episode
    spikes = np.asarray(count[:,:,columns],dtype=np.float64)
    displacement = voltage[:,:,vcols]-REST if len(vcols) else np.empty((*spikes.shape[:2],0))
    return rows, spikes, displacement


def features(spikes,voltage,mode,unit=-1):
    n = len(spikes)
    pooled = np.sqrt(spikes.sum(2))
    raster = np.sqrt(spikes.reshape(n,-1))
    gates = spikes.sum((1,2))>0
    if mode=='single_spike':
        unit_activity = np.sqrt(spikes[:,:,unit])
        return unit_activity,unit_activity.any(1)
    if mode=='pooled_linear':
        if spikes.shape[2]==2:
            pooled = np.c_[pooled,np.sqrt(spikes[:,:,0])-np.sqrt(spikes[:,:,1])]
        return pooled,gates
    if mode=='ridge_history':
        previous = np.vstack([raster[:1],raster[:-1]])
        return np.c_[raster,previous],gates
    if mode=='ridge_voltage':
        if not voltage.size:
            raise ValueError('voltage not recorded for the selected group')
        return np.c_[raster,voltage.reshape(n,-1)/4.], gates|(abs(voltage).max((1,2))>=.10)
    return raster,gates


def arrays(episodes,mode,unit=-1):
    x,active,rows = [],[],[]
    for r,s,v in episodes:
        f,g = features(s,v,mode,unit)
        x.append(f); active.append(g); rows.extend(r)
    return np.concatenate(x),np.concatenate(active),data(rows)


def ridge(x,y,simple=False):
    center = x.mean(0)
    x = x-center
    covariance = x@x.T
    scale = max(float(np.diag(covariance).mean()),1e-7)
    strength = scale*(1.e-6 if simple else .25)
    offset = float(y.mean())
    coefficient = x.T@np.linalg.solve(covariance+strength*np.eye(len(y)),y-offset)
    return coefficient,center,offset


def evaluate_binary(score, gate, labels, task, threshold):
    c,_,_,_,f,a = labels
    y,competing = (f,a) if task=='forward' else (a,f)
    action = (score>=threshold)&gate
    def ratio(mask):
        return float(action[mask].mean()) if np.any(mask) else None
    valid_near = np.char.startswith(c,'near_')
    valid_far = np.char.startswith(c,'far_')
    postive_fixed,negative_fixed = (valid_far,valid_near) if task=='forward' else (valid_near,valid_far)
    diff = score[postive_fixed,None]-score[negative_fixed][None,:]
    roc = float(np.mean((diff>0)+.5*(diff==0)))
    cross = ratio(competing)
    false = {key:ratio(c==key) for key in ('empty','black')}
    q = P['whole_trajectory_thresholds']
    recall = ratio(y)
    passed = (recall is not None and cross is not None and None not in false.values() and
              recall>=q['positive_recall'] and cross<=q['max_cross_response'] and
              max(false.values())<=q['max_false_activation'] and roc>=q['min_far_near_auroc'])
    return dict(pass_=bool(passed),positive_n=int(y.sum()),positive_recall=recall,opposite_n=int(competing.sum()),
                cross_response=cross,near_activation=ratio(valid_near),far_activation=ratio(valid_far),
                false_activation=false,paired_range_auroc=roc,flow_positive_recall=ratio((c=='flow')&y),
                flow_negative_activation=ratio((c=='flow')&~y),threshold=float(threshold))


def evaluate_turn(estimate, gate, labels):
    _,_,angle,vis,_,_ = labels
    output = np.where(gate,estimate,0.)
    off = vis&(abs(angle)>=5)
    center = vis&(abs(angle)<=2)
    acc = float((np.sign(output[off])==np.sign(angle[off])).mean())
    mae = float(np.mean(abs(output[vis]-angle[vis])))
    command = np.where(abs(output)<=2,0.,np.clip(-.48*output,-6,6))
    bias = float(abs(command[center]).mean())
    q=P['turn_gate']
    return dict(pass_=bool(acc>=q['min_direction'] and mae<=q['max_mae_degrees'] and bias<=q['max_abs_center_command_degrees']),
                direction_correct=int((np.sign(output[off])==np.sign(angle[off])).sum()),direction_n=int(off.sum()),
                direction_accuracy=acc,angular_mae=mae,center_n=int(center.sum()),abs_center_action=bias)


def select_unit(episodes,task):
    rows = [r for episode in episodes for r in episode[0]]
    counts = np.concatenate([np.sqrt(e[1].sum(1)) for e in episodes])
    _,_,angle,vis,f,a = data(rows)
    y = angle if task=='turn' else f if task=='forward' else a
    keep = vis if task=='turn' else np.ones(len(y),bool)
    x = counts[keep]-counts[keep].mean(0)
    objective = abs(x.T@(y[keep]-y[keep].mean()))/np.maximum(np.linalg.norm(x,axis=0),1.e-8)
    return int(np.argmax(objective))


def rank(m,task):
    if task=='turn':
        return (-m['direction_accuracy'],m['angular_mae'],m['abs_center_action'])
    return (-m['positive_recall']+.5*(max(m['false_activation'].values())+m['cross_response']),
            -m['paired_range_auroc'])


def reference_reuse(layout,bank):
    old = dict(np.load(R8/'channels/forward_readout.npz'))
    report = {'R8_forward':{},'R8_VP_turn':{},'R8_existing_trajectories':{}}
    for split,episodes in bank.items():
        d = [raw(e,layout['DNpe017'],[]) for e in episodes]
        x,active,labels = arrays(d,'ridge_spike')
        score=(x-old['center'])@old['weight']+old['intercept']
        report['R8_forward'][split] = {k:evaluate_binary(score,g,labels,'forward',.5)
                                     for k,g in [('original',np.ones(len(score),bool)),('zero_guard_only',active)]}
        vp = dict(np.load(R8/'readout/VP_ridge.npz'))
        d = [raw(e,layout['VP_R8'],[]) for e in episodes]
        x,active,labels = arrays(d,'ridge_spike')
        score=(x-vp['center'])@vp['weight']+vp['intercept']
        report['R8_VP_turn'][split] = evaluate_turn(score,np.ones(len(active),bool),labels)
    source_layout = dict(np.load(R8/'collect_final/groups.npz'))
    for archive in ('collect_final','center'):
        windows, centered, active_action = 0, 0, 0
        for path in sorted((R8/archive).glob('*_static_*.npz')):
            counts = np.load(path,allow_pickle=False)['counts']
            with path.with_suffix('.json').open() as stream:
                raw_rows = json.load(stream)
            rows = raw_rows['rows'] if isinstance(raw_rows,dict) else raw_rows
            for row,c in zip(rows,counts,strict=True):
                error = row.get('error_before',row.get('actual_error'))
                estimate = predict_online(vp,c[:,source_layout['VP']],None)
                windows+=1
                if abs(error)<=2:
                    centered+=1
                    active_action+=abs(estimate)>2
        report['R8_existing_trajectories'][archive] = dict(windows=windows,central_windows=centered,nonzero_vp_command_on_central=active_action)
    return report


def run(source,out):
    out.mkdir(parents=True,exist_ok=False)
    layout = dict(np.load(source/'layout.npz'))
    bank = {split:load(split,source) for split in P['trajectory_seeds']}
    voltage_map = {int(c):i for i,c in enumerate(layout['voltage_count_columns'])}
    metrics, selected, summaries = {},{},{}
    for task,groups in MOTION.items():
        metrics[task] = {}
        eligible = []
        for group in groups:
            columns = layout[group]
            if not len(columns):
                continue
            vcols = [voltage_map[int(c)] for c in columns if int(c) in voltage_map]
            episodes = {k:[raw(e,columns,vcols) for e in values] for k,values in bank.items()}
            unit = select_unit(episodes['dev'],task)
            for mode in MODES:
                if not len(vcols) and mode=='ridge_voltage':
                    continue
                d = {k:arrays(e,mode,unit) for k,e in episodes.items()}
                x,g,labels = d['dev']
                _,_,angle,vis,forward,attack = labels
                y = angle if task=='turn' else forward if task=='forward' else attack
                candidates = vis if task=='turn' else np.ones(len(y),bool)
                w,mean,bias = ridge(x[candidates],y[candidates],simple=mode in ('single_spike','pooled_linear'))
                if task=='turn':
                    threshold = 0.
                    evaluation = {k:evaluate_turn((x-mean)@w+bias,g,d) for k,(x,g,d) in d.items()}
                else:
                    dev_score = (x-mean)@w+bias
                    values = np.unique(np.r_[dev_score,.5,np.max(dev_score)+1.e-8])
                    def dev_quality(t):
                        metric = evaluate_binary(dev_score,g,labels,task,t)
                        return (not metric['pass_'],rank(metric,task),abs(t-.5))
                    threshold = float(min(values,key=dev_quality))
                    evaluation = {k:evaluate_binary((x-mean)@w+bias,g,d,task,threshold) for k,(x,g,d) in d.items()}
                key = f'{group}__{mode}'
                result = dict(group=group,mode=mode,unit_bodyId=int(layout['body_ids'][columns[unit]]) if mode=='single_spike' else None,
                              dev=evaluation['dev'],validation=evaluation['validation'],test=evaluation['test'])
                metrics[task][key] = result
                if result['validation']['pass_']:
                    eligible.append((result,key))
                path = out/f'{task}__{key}.npz'
                np.savez_compressed(path,group=group,mode=mode,unit=unit,columns=columns,voltage_columns=vcols,
                                    coefficients=w,center=mean,intercept=bias,threshold=threshold)
            totals = {}
            for split,seq in episodes.items():
                totals[split] = {name:{'spikes':int(e[1].sum()),'windows':len(e[0]),
                                       'max_abs_voltage_displacement_mV':float(abs(e[2]).max()) if e[2].size else None}
                                 for name,e in zip(CONDITIONS,seq,strict=True)}
            summaries[group]=totals
        eligible.sort(key=lambda x:(rank(x[0]['validation'],task),x[1]))
        selected[task] = []
        seen = set()
        for result,key in eligible:
            if result['group'] in seen:
                continue
            seen.add(result['group'])
            permitted = not (task=='attack' and result['group'] in ('LC10a','AOTU019','AOTU025'))
            selected[task].append(result|{'model_file':f'{task}__{key}.npz','closed_loop_eligible':bool(result['test']['pass_'] and permitted)})
            if len(selected[task])==P['max_candidates_per_action']:
                break
    save(out/'screen.json',dict(metrics=metrics,selected=selected,activity=summaries,legacy=reference_reuse(layout,bank),
                                thresholds=P['whole_trajectory_thresholds']))
    print(json.dumps({k:[(x['group'],x['mode'],x['closed_loop_eligible']) for x in v] for k,v in selected.items()}),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('source',type=Path)
    arg.add_argument('out',type=Path)
    args=arg.parse_args()
    run(args.source,args.out)
