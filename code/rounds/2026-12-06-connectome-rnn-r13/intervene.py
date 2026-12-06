"""Replay a saved readout under an explicit intervention; no retraining."""
import argparse
import json
from pathlib import Path

import numpy as np

from controller import Connectome,evaluate


def run(directory,output,condition='no_dn',all_lamina=False):
    report=json.loads((directory/'report.json').read_text(encoding='utf-8'))
    p=report['settings']
    if condition=='no_dn' and p.get('readout')!='vnc':
        raise ValueError('This intervention requires a VNC readout')
    net=Connectome(p['root'],p['min_contacts'],p['gain'],infer_l3=p['infer_l3'],readout=p['readout'],infer_all_lamina=all_lamina or p.get('infer_all_lamina',False))
    with np.load(directory/'readout.npz',allow_pickle=False) as model:
        np.testing.assert_array_equal(model['body_ids'],net.body_ids[net.outputs])
        weights=model['weights']
    result=evaluate(net,weights,p['eval_seed'],p['steps'],p['episodes'],p['horizon'],condition)
    result['all_lamina_proposals_enabled']=bool(all_lamina or p.get('infer_all_lamina',False))
    with output.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(condition,result['reached'],'/',result['episodes'],'settled',result['settled'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--condition',choices=('no_dn','connected'),default='no_dn')
    ap.add_argument('--all-lamina',action='store_true')
    a=ap.parse_args()
    run(a.directory,a.output,a.condition,a.all_lamina)
