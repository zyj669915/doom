"""Locked no-motion centered scene and black transition probe for existing readouts."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from control import Arena, Setup, bank, make_map, save_json, command
from readout import ALGORITHMS, GROUPS, predict_online


def run(directory, readouts):
    directory.mkdir(parents=True,exist_ok=False)
    spec = {'seed':82200,'angles':[0,0]}
    cases = bank(spec,'center')
    scenarios = [replace(cases[0],depth=312,background=15,width=43),replace(cases[1],depth=382,background=38,width=52)]
    windows = ['visible']*5+['black']*3+['recovery']*4
    save_json(directory/'fixed_protocol.json',{'cases':[x.name for x in scenarios],'windows':windows,
              'note':'Actual target centered, no physical motion, dark mask applied to optical input for three tics. All pre-existing readouts held fixed.'})
    setup = Setup()
    models = {(k,a):dict(np.load(readouts/f'{k}_{a}.npz')) for k in GROUPS for a in ALGORITHMS if len(setup.indices[k])}
    all_scores = []
    for case in scenarios:
        arena = Arena(case,make_map(case,directory/'wads'),directory,0)
        setup.brain.reset()
        history,rows,inputs,counts = {},[],[],[]
        try:
            for i,phase in enumerate(windows):
                image = arena.frame()
                observed = np.zeros_like(image) if phase=='black' else image
                spikes,frame = setup.observation(observed)
                record = spikes.cpu().numpy().astype(np.uint16)
                if abs(arena.previous['error_deg'])>.01:
                    raise RuntimeError('The instrument center is not aligned to a fixed target')
                row = {'case':case.name,'tic':i+1,'phase':phase,'actual_error':arena.previous['error_deg'], 'models':{}}
                for (k,a),model in models.items():
                    raw = record[:,setup.indices[k]]
                    estimate = predict_online(model,raw,history.get(k))
                    row['models'][f'{k}/{a}'] = {'estimate':estimate,'requested_turn_if_enabled':command(estimate)}
                history = {k:record[:,setup.indices[k]] for k in GROUPS}
                inputs.append(frame)
                counts.append(record)
                rows.append(row)
                arena.step((0.,0.,0.,0.))
        finally:
            arena.close()
        np.savez_compressed(directory/f'{case.name}.npz',intensity=inputs,counts=counts)
        save_json(directory/f'{case.name}.json',rows)
        all_scores.extend(rows)
    report = {}
    for identifier in all_scores[0]['models']:
        report[identifier] = {}
        for phase in ('visible','black','recovery'):
            rows = [row for row in all_scores if row['phase']==phase]
            a = np.asarray([row['models'][identifier]['requested_turn_if_enabled'] for row in rows])
            y = np.asarray([row['models'][identifier]['estimate'] for row in rows]).reshape(2,-1)
            report[identifier][phase] = {'n':len(a),'mean_command':float(a.mean()),'mean_abs_command':float(abs(a).mean()),
                                         'mean_abs_estimate':float(abs(y).mean()),
                                         'mean_abs_estimate_drift':float(abs(np.diff(y,axis=1)).mean())}
    save_json(directory/'summary.json',report)
    print(json.dumps({k:report[k] for k in ('VP/ridge','VNC/ridge_history')}),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('readouts',type=Path)
    args = p.parse_args()
    run(args.directory,args.readouts)
