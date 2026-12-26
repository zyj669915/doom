"""Extend only the negative exemplar bank; preserve R28 gains and decision threshold."""
from pathlib import Path
import argparse
import numpy as np
from roster_exam import StaticRecognizer,sha,test
from roster_vision import F,ALLY,sense,encode,read_json,load_npz,save_npz,save_json

BASE=Path('runs/r28-v5')


def extend(folder,out):
    cfg=read_json(folder/'cases.json')
    if not cfg['training']:
        raise ValueError('Training set required')
    model=StaticRecognizer(BASE)
    windows=[]
    for frame,r in zip(load_npz(folder/'frames.npz')['frames'],cfg['rows'],strict=True):
        assert r['side']==0
        x=159.5-F*np.tan(np.deg2rad(r['friend']))
        windows.append(sense(frame,x+np.arange(-20,21,2),model.m))
    bank=encode(np.concatenate(windows),model.m)
    m=model.m
    m['bank']=np.concatenate([m['bank'],bank])
    m['labels']=np.r_[m['labels'],np.full(len(bank),ALLY)]
    out.mkdir(parents=True,exist_ok=False)
    save_npz(out/'vision.npz',**m)
    save_json(out/'decision.json',dict(model.cfg,model=sha(out/'vision.npz')))
    save_json(out/'train.json',dict(roots=read_json(BASE/'train.json')['roots']+[str(folder)],
              parent=model.cfg['model'],extra_windows=len(bank),frames=len(windows)))


def check(folder,out):
    cfg=read_json(folder/'cases.json')
    assert not cfg['training']
    frames=load_npz(folder/'frames.npz')['frames']
    before=StaticRecognizer(BASE)
    after=StaticRecognizer(out)
    assert after.cfg['threshold']==before.cfg['threshold']
    rows=[]
    for frame,r in zip(frames,cfg['rows'],strict=True):
        row=r.copy()
        for key,recognizer in [('before',before),('after',after)]:
            pred=recognizer(frame)
            err=abs(pred['bearing']-r['enemy']) if r['side'] else None
            passed=(pred['found'] and pred['kind']==3001 and err<=2) if r['side'] else not pred['found']
            row[key]=dict(pred,error=err,passed=passed)
        rows.append(row)
    for key in ('before','after'):
        for side in (0,1,-1):
            group=[r[key] for r in rows if r['side']==side]
            print(key,side,sum(x['passed'] for x in group),len(group),flush=True)
    for r in rows:
        if not r['after']['passed']:
            print(r)
    save_json(out/(folder.name+'.json'),dict(source=str(folder),model=after.cfg['model'],rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--extend',type=Path)
    p.add_argument('--check',type=Path)
    p.add_argument('--regression',action='store_true')
    args=p.parse_args()
    if args.extend:
        extend(args.extend,args.out)
    if args.check:
        check(args.check,args.out)
    if args.regression:
        for part in ['flat','room','left','right','fresh']:
            test(args.out,Path('runs')/('r28-hold-'+part))
