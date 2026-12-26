"""Freeze threshold from separate development rooms, then score every held-out frame."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
from roster_vision import ROSTER,ALLY,scores,predict,load_npz,read_json,save_json,F
from PIL import Image


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class StaticRecognizer:
    """One visible target at most. Scores are margins, not probabilities."""
    def __init__(self,out):
        self.cfg=read_json(out/'decision.json')
        if self.cfg['model']!=sha(out/'vision.npz'):
            raise ValueError('Calibration does not match recognition model')
        self.m=load_npz(out/'vision.npz')

    def __call__(self,frame):
        if frame.shape!=(240,320,3) or frame.dtype!=np.uint8:
            raise ValueError('Expected 320x240 RGB uint8 image at horizontal FOV 120')
        p=predict(scores(frame,self.m))
        return dict(found=p['score']>self.cfg['threshold'],
                    bearing=float(np.degrees(np.arctan2(159.5-p['x'],F))),**p)


def calibrate(out):
    rows=sum((read_json(out/f'r28-{f}.json') for f in ('dev','devroom')),[])
    lo=min(r['score'] for r in rows if r['label'] in ROSTER)
    hi=max(r['score'] for r in rows if r['label'] not in ROSTER)
    if lo<=hi:
        raise ValueError('Development positives and negatives overlap')
    cfg=dict(threshold=(lo+hi)/2,dev_min_positive=lo,dev_max_negative=hi,
             model=sha(out/'vision.npz'),tolerance=2)
    print(cfg)
    save_json(out/'decision.json',cfg)


def test(out,folder):
    cfg=read_json(out/'decision.json')
    assert cfg['model']==sha(out/'vision.npz')
    meta=read_json(folder/'config.json')
    assert meta['test'] and str(folder) not in read_json(out/'train.json')['roots']
    recognize=StaticRecognizer(out)
    rows=[]
    for k in [*ROSTER,ALLY,0]:
        z=load_npz(folder/f'{k}.npz')
        assert abs(z['fov']-120)<1
        for j,(frame,angle) in enumerate(zip(z['frames'],z['angles'])):
            p=recognize(frame)
            found=p['found']
            bearing=p['bearing']
            err=abs(bearing-angle) if k in ROSTER and found else None
            ok=(found and p['kind']==k and err<=cfg['tolerance']) if k in ROSTER else not found
            rows.append(dict(label=k,index=j,angle=float(angle),error=err,passed=bool(ok),**p))
    subset=[r for r in rows if r['label'] in ROSTER]
    negative=[r for r in rows if r['label'] not in ROSTER]
    stat=dict(n=len(rows),targets=len(subset),negative=len(negative),
              recognized=sum(r['found'] for r in subset),correct=sum(r['found'] and r['kind']==r['label'] for r in subset),
              false_positive=sum(r['found'] for r in negative),passed=sum(r['passed'] for r in rows),
              max_error=max([r['error'] for r in subset if r['found']],default=None))
    report=dict(folder=str(folder),config=meta,rule=cfg,stats=stat,rows=rows)
    print(folder,stat,flush=True)
    for r in [r for r in rows if not r['passed']][:10]:
        print(r)
    save_json(out/(folder.name+'-test.json'),report)


def identity_control(out,folders):
    recognize=StaticRecognizer(out)
    rows=[]
    for folder in folders:
        if read_json(folder/'config.json')['mixed']:
            continue
        a,b=[load_npz(folder/f'{k}.npz')['frames'] for k in (3001,-3001)]
        if not np.array_equal(a,b):
            raise ValueError('Control pair differs visually')
        rows.extend(dict(folder=str(folder),index=i,flag='friend',**recognize(f))
                    for i,f in enumerate(b))
    save_json(out/'identity-control.json',rows)
    print('Same appearance false positives',sum(r['found'] for r in rows),len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--calibrate',action='store_true')
    p.add_argument('--test',type=Path,nargs='+')
    p.add_argument('--image',type=Path)
    p.add_argument('--control',type=Path,nargs='+')
    args=p.parse_args()
    if args.calibrate:
        calibrate(args.model)
    if args.image:
        result=StaticRecognizer(args.model)(np.asarray(Image.open(args.image).convert('RGB')))
        print(dict(enemy=ROSTER[result['kind']] if result['found'] else None,
                   bearing=result['bearing'] if result['found'] else None,margin=result['score']))
    for folder in args.test or []:
        test(args.model,folder)
    if args.control:
        identity_control(args.model,args.control)
