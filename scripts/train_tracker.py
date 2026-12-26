"""R30 tracker: train the motor combination on recorded motion and score new runs."""
import argparse
from pathlib import Path
import numpy as np
from tracking_world import world,truth,ROSTER,save_json,save_npz,arena
from static_enemy import (ColourConnectome, StaticTurnRuntime,SCALE,apply_checkpoint,project,
                          read_json,load_npz)
from roster_exam import StaticRecognizer
from roster_vision import scores,GRID,F


from tracking_cases import act

def record(out):
    out.mkdir(parents=True,exist_ok=False)
    labels=[]
    frames=[]
    for j,k in enumerate([3001,3002,9,66,0,0]):
        s=(-1)**j
        with world(out/str(j),k,side=s,yaw=s*19,distance=205,speed=.52,half=120,
                   ally='blue' if j%2==0 else 'marine') as g:
            for i in range(36):
                a=truth(g)
                frames.append(g.frame())
                turn=s*(-.12 if i<12 else .056 if i<26 else -.04)
                act(g,turn)
                b=truth(g)
                t=a['actors'].get('R30Mover')
                labels.append(dict(trial=j,kind=k,dyaw=float(arena.wrap(b['yaw']-a['yaw'])),
                    angle=t['error'] if t else None,
                    drift=b['actors']['R30Mover']['bearing']-t['bearing'] if t else None))
        print(j,flush=True)
    save_npz(out/'motion.npz',frames=frames)
    save_json(out/'labels.json',labels)


if __name__=='__main__':
    record(Path('runs/r30-motion-train'))
