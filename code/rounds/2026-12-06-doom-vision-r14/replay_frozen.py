"""R15 matched replay using the original R14 Doom-trained readout, NO training.

Uses exactly the recorded R14 held-out layouts and horizon, then tests mirrored
turns separately. Reports both original stop metric and strict command stop.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arena import Layout,INTERFACE_VERSION,FOV
from colour_controller import ColourConnectome
from experiment import evaluate,summary


def stop_summary(result):
    rows=[]
    for trial in result['outcomes']:
        t=trial['track'];last=t[-5:];l=trial['layout'];arrivals=[r['t'] for r in t if r['distance']<75]
        first=arrivals[0] if arrivals and l['target'] else None
        after=[r for r in t if first is not None and r['t']>=first]
        rows.append(dict(layout=l['name'],target=l['target'],arrived=trial['arrived'],first_arrival=first,
                         min_distance=min(r['distance'] for r in t),final_distance=t[-1]['distance'],
                         total_motion=sum(r['motion'] for r in t),after_arrival_motion=sum(r['motion'] for r in after),
                         last5_motion=sum(r['motion'] for r in last),
                         last5_max_forward=max(r['action'][1] for r in last),
                         last5_no_forward_pulses=all(not r['actuator']['pulses'] if r['actuator'] is not None else r['action'][1]*19<=.2 for r in last),
                         strict_target_stop=bool(l['target'] and all(r['distance']<75 for r in last) and sum(r['motion'] for r in last)<1. and all(r['action'][1]*19<=.2 for r in last)),
                         strict_no_target_rest=bool(not l['target'] and sum(r['motion'] for r in t)<1.)))
    return rows


def run(source,output,engine,conditions):
    original=json.loads((source/'report.json').read_text(encoding='utf-8'));p=original['settings']
    if original['engine']!='doom':raise ValueError('Use the original Doom-trained readout')
    cases=[Layout(**r['layout']) for r in original['results']['normal']['outcomes']]
    net=ColourConnectome(p['root'],readout=p['readout'],baseline=96/255,colour=not p['grayscale'])
    with np.load(source/'readout.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['body_ids'],net.body_ids[net.outputs]);weights=z['weight']
    if net.stats['graph_manifest_sha256']!=original['network']['graph_manifest_sha256']:
        raise RuntimeError('Frozen graph manifest differs from original training')
    output.mkdir(parents=True,exist_ok=False)
    report=dict(engine=engine,interface_version=INTERFACE_VERSION,requested_fov=FOV,
                source=str(source.resolve()),readout_sha256=hashlib.sha256((source/'readout.npz').read_bytes()).hexdigest(),
                training_steps=0,source_settings=p,results={},status='RUNNING')
    args=SimpleNamespace(engine=engine,output=output,steps=p['steps'],horizon=p['horizon'])
    try:
        for c in conditions:
            r=evaluate(net,weights,args,cases,c);r['summary']=summary(r);r['stop_diagnosis']=stop_summary(r)
            report['results'][c]=r
            print(c,r['summary'],flush=True)
            (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        report['status']='COMPLETE'
    except Exception as e:
        report['status']='BLOCKED_OR_FAILED';report['error']=str(e)
        raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--engine',choices=('doom','synthetic'),default='doom')
    p.add_argument('--conditions',nargs='+',choices=('normal','blank','no_edges'),default=['normal','blank','no_edges'])
    a=p.parse_args();run(a.source,a.output,a.engine,a.conditions)
