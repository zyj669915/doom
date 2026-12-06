"""Group-isolated continuous E2 readout fitting and locked test scoring."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


P = json.loads(Path(__file__).with_name('protocol.json').read_text())
GROUPS = ('VP','DN','DNa02','DNp20','VNC','DNpe017','MN9')
ALGORITHMS = ('centroid','ridge','ridge_history')


def data_from(directory):
    data = {}
    for split in P['collection']:
        episodes = []
        for path in sorted(directory.glob(f'{split}_static_*.json')):
            payload = json.loads(path.read_text())
            raw = dict(np.load(path.with_suffix('.npz'),allow_pickle=False))
            if len(payload['rows'])==P['collection_control_tics']:
                episodes.append(payload|raw)
        if len(episodes)!=len(P['collection'][split]['angles']):
            raise RuntimeError(f'{split} has {len(episodes)} complete trajectories')
        data[split] = episodes
    case_ids = [e['case']['seed'] for split in data.values() for e in split]
    if len(set(case_ids))!=len(case_ids):
        raise RuntimeError('game seed reused across splits')
    return data


def features(raw, previous, algorithm):
    count = np.asarray(raw,dtype=np.float64).reshape(-1)
    if algorithm=='ridge_history':
        last = count if previous is None else np.asarray(previous,dtype=np.float64).reshape(-1)
        return np.r_[np.sqrt(count),np.sqrt(last)]
    return np.sqrt(count) if algorithm=='ridge' else count


def dataset(episodes, group, algorithm):
    x, rows = [], []
    for episode in episodes:
        prior = None
        for row,count in zip(episode['rows'],episode['counts'],strict=True):
            raw = count[:,group]
            x.append(features(raw,prior,algorithm))
            rows.append(row|{'case':episode['case']['name']})
            prior = raw
    return np.stack(x), rows


def ridge(x,y,algorithm):
    center = x.mean(0)
    x = x-center
    gram = x@x.T
    reg = max(1e-8,P['ridge_alpha_over_mean_gram_diagonal']*np.diag(gram).mean())
    target = float(y.mean())
    coefficient = x.T@np.linalg.solve(gram+reg*np.eye(len(y)),y-target)
    return dict(algorithm=algorithm,center=center,weight=coefficient,intercept=target,regularization=reg)


def centroid(x, angles):
    left,right = x[angles<0].mean(0),x[angles>0].mean(0)
    weight = right-left
    scale = max(.5*(weight@weight),1e-8)
    return dict(algorithm='centroid',center=(left+right)/2,
                weight=weight/scale*abs(angles).mean(),intercept=0.,regularization=0.)


def predict_online(model, raw, previous):
    x = features(raw,previous,str(model['algorithm']))
    return float((x-model['center'])@model['weight']+model['intercept'])


def avg_or_none(x):
    return float(np.mean(x)) if len(x) else None


def mean_ranks(x):
    _, inverse, count = np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(count)-(count+1)/2)[inverse]


def score(prediction, rows):
    y = np.asarray([r['error_before'] for r in rows])
    black = np.asarray([r['black'] for r in rows])
    vis = np.asarray([r['stimulus_visible'] for r in rows])
    left_right = vis & (abs(y)>=P['off_center_min_degrees_for_sign'])
    near_zero = vis & (abs(y)<=P['turn_deadband_degrees'])
    actual_ranks, predicted_ranks = mean_ranks(y[vis]), mean_ranks(prediction[vis])
    spearman = float(np.corrcoef(actual_ranks,predicted_ranks)[0,1]) if np.std(actual_ranks) and np.std(predicted_ranks) else None
    names = [r['case'] for r in rows]
    next_same = np.asarray([a==b for a,b in zip(names[:-1],names[1:])])
    context = next_same & vis[:-1] & vis[1:]
    still = context & (abs(np.diff(y))<=.03)
    transitions = context & ~still
    correct = int(np.count_nonzero(np.sign(prediction[left_right])==np.sign(y[left_right])))
    return dict(n=int(vis.sum()), angle_mae=avg_or_none(abs(prediction[vis]-y[vis])),
                zero_predictor_mae=avg_or_none(abs(y[vis])), sign_correct=correct, sign_n=int(left_right.sum()),
                sign_accuracy=correct/max(int(left_right.sum()),1),spearman=spearman,
                near_zero_n=int(near_zero.sum()), near_zero_action_mean=avg_or_none(-.48*prediction[near_zero]),
                near_zero_action_abs_mean=avg_or_none(abs(.48*prediction[near_zero])), black_n=int(black.sum()),
                black_mean_angle=avg_or_none(prediction[black]),black_abs_angle=avg_or_none(abs(prediction[black])),
                black_motion_fraction=avg_or_none(abs(prediction[black])>P['turn_deadband_degrees']),
                stable_pairs=int(still.sum()), drift_at_fixed_angle=avg_or_none(abs(np.diff(prediction)[still])),
                transition_pairs=int(transitions.sum()), transition_mae=avg_or_none(abs(np.diff(prediction)[transitions]-np.diff(y)[transitions])))


def event_readout(episodes, groups, task):
    selected = groups['DNpe017' if task=='forward' else 'MN9']
    if not len(selected):
        return {'verdict':'UNVERIFIED','reason':'No annotated units found','units':0}
    raw = {}
    for split,segment in episodes.items():
        x, rows = dataset(segment,selected,'ridge')
        y = []
        for row in rows:
            if task=='forward':
                positive = row['stimulus_visible'] and abs(row['error_before'])<=12 and row['range_before']>260
            else:
                positive = row['stimulus_visible'] and abs(row['error_before'])<=6 and row['range_before']<=330
            y.append(positive)
        raw[split] = x,np.asarray(y),rows
    x,y,_ = raw['dev']
    model = ridge(x,y,'ridge')
    summary = {}
    for split,(x,y,rows) in raw.items():
        pred = (x-model['center'])@model['weight']+model['intercept']
        predicted = pred>=.5
        black = np.array([row['black'] for row in rows])
        summary[split] = dict(n=len(y),positive=int(y.sum()),positive_detected=int((predicted&y).sum()),
                              false_positive=int((predicted&~y).sum()),black_positive=int((predicted&black).sum()),
                              active_rows=int((x.sum(1)>0).sum()),total_spikes=int((x*x).sum()),
                              positive_mean_score=avg_or_none(pred[y]),negative_mean_score=avg_or_none(pred[~y]))
    return {'verdict':'UNVERIFIED','units':len(selected),
            'reason':'Offline stimulus proxy. No actuator or causal evidence of an independent channel.','summary':summary}


def run(collection, out):
    out.mkdir(parents=True,exist_ok=False)
    episodes = data_from(collection)
    groups = dict(np.load(collection/'groups.npz'))
    by_group, eligible, checksums = {}, [], {}
    predictions = []
    for name in GROUPS:
        by_group[name] = {}
        if len(groups[name])==0:
            continue
        for algorithm in ALGORITHMS:
            x,rows = dataset(episodes['dev'],groups[name],algorithm)
            keep = np.asarray([r['stimulus_visible'] for r in rows])
            y = np.asarray([r['error_before'] for r in rows])[keep]
            model = centroid(x[keep],y) if algorithm=='centroid' else ridge(x[keep],y,algorithm)
            path = out/f'{name}_{algorithm}.npz'
            np.savez_compressed(path,**model)
            checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            metrics = {}
            for split in ('dev','val','offline_test'):
                x,rows = dataset(episodes[split],groups[name],algorithm)
                estimate = (x-model['center'])@model['weight']+model['intercept']
                metrics[split] = score(estimate,rows)
                predictions.extend([{'group':name,'algorithm':algorithm,'split':split,'estimate':float(e),**row}
                                    for e,row in zip(estimate,rows,strict=True)])
            by_group[name][algorithm] = metrics
            v = metrics['val']
            if (v['sign_accuracy']>=P['development_gate_min_sign_accuracy'] and
                v['angle_mae']<=min(P['development_gate_max_angle_mae_deg'],v['zero_predictor_mae'])):
                eligible.append(dict(group=name,algorithm=algorithm,val_angle_mae=v['angle_mae'],val_sign_accuracy=v['sign_accuracy']))
    eligible.sort(key=lambda x:(x['val_angle_mae'],-x['val_sign_accuracy'],x['group'],x['algorithm']))
    selected = []
    # Visual projection is an engineering comparator. A downstream candidate has priority.
    downstream = next((x for x in eligible if x['group'] in ('DN','VNC','DNa02','DNp20','DNpe017')),None)
    if downstream:
        selected.append(downstream)
    for item in eligible:
        if item['group'] not in {x['group'] for x in selected}:
            selected.append(item)
        if len(selected)==2:
            break
    events = {task:event_readout(episodes,groups,task) for task in ('forward','attack')}
    (out/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in predictions))
    result = dict(metrics=by_group,eligible=eligible,selected=selected,controller_sha256=checksums,channels=events,
                  trajectories={k:[e['case']['name'] for e in v] for k,v in episodes.items()},
                  selection='validation only; first eligible downstream candidate prioritized')
    (out/'readouts.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('selected',selected,'\nchannels',events,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('collection',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    run(args.collection,args.out)
