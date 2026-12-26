"""Closed loop with only retinal projection and fixed DNa02 readout."""
import argparse
from pathlib import Path
import numpy as np
from static_enemy import ColourConnectome,StaticTurnRuntime,SCALE,project,apply_checkpoint,save_npz,save_json
from tracking_world import world,truth,arena
from tracking_cases import act,suite
from track_cpu import parallelize
from neural_guard import check

class Brain:
    def __init__(self,path):
        check(path)
        self.net=ColourConnectome()
        apply_checkpoint(self.net,path)
        self.motor=StaticTurnRuntime(self.net,SCALE)
        parallelize(self)

    def step(self,frame):
        rgb,mask=project(self.net,frame,120.)
        return self.motor.step(rgb,mask)['turn']

def score(rows):
    a=rows[0]['before']['actors']
    targets=[k for k in a if k!='R30Friend']
    if not targets:
        drift=max(abs(arena.wrap(r['after']['yaw']-rows[0]['before']['yaw'])) for r in rows)
        return dict(drift=float(drift),passed=bool(drift<=2))
    def errors(key):
        return np.abs([r['after']['actors'][key]['error'] for r in rows])
    def first(key):
        return next((i+1 for i,e in enumerate(errors(key)) if e<=2),len(rows)+1)
    k=min(targets,key=first)
    e=errors(k)
    t=first(k)
    held=e[min(t-1,len(e)-1):]
    friend='R30Friend' in a and any(np.all(errors('R30Friend')[j:j+5]<=3) for j in range(len(e)-4))
    limit=40 if abs(a[k]['error'])>60 else 12
    return dict(target=k,acquired=t if t<=len(e) else None,mean=float(e.mean()),last5=float(max(e[-5:])),
                ratio=float(np.mean(held<=3)),friend=friend,
                passed=bool(t<=limit and np.mean(held<=3)>=.9 and max(e[-5:])<=2 and not friend))

def run(args):
    brain=Brain(args.model)
    for name in args.cases:
        folder=args.out/name
        folder.mkdir(parents=True,exist_ok=False)
        case=suite()[name].copy()
        steps=case.pop('steps')
        brain.motor.reset()
        rows=[]
        frames=[]
        with world(folder,**case) as g:
            for i in range(steps):
                frames.append(g.frame())
                cmd=brain.step(frames[-1])
                before=truth(g)
                act(g,cmd)
                rows.append(dict(before=before,after=truth(g),command=cmd))
            frames.append(g.frame())
        summary=score(rows)
        save_npz(folder/'frames.npz',frames=frames)
        save_json(folder/'report.json',dict(model=str(args.model),case=case,summary=summary,rows=rows))
        print(name,summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('cases',nargs='+',choices=suite())
    run(p.parse_args())
