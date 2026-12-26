"""R29. A rendered team uniform for the same base actor. No label buffer."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import argparse
import numpy as np
from PIL import Image
from roster import arena,scene,ROSTER,save_json,save_npz

# This map-only class inherits its sprite and geometry from DoomImp.
UNIFORM=b"""actor CyanAlly : DoomImp 15901
{
    +FRIENDLY
    Translation "0:255=[0,100,150]:[90,255,255]"
}
"""


@contextmanager
def uniform_stage(out,distance,side,brick,kind=3001):
    original=arena.pack
    offset=side*(87 if kind==7 else 64)
    def build(entries,path):
        entries=list(entries)
        m=entries[1][1].decode()
        if brick:
            m=m.replace('R14WALL','BRICK7').replace('texturefloor="R14BASE"','texturefloor="FLOOR4_8"')
        def actor(k,y,friend):
            return (f'\nthing {{x={48+distance}.0; y={y}.0; angle=180; type={k}; dormant=true; '
                    f'friend={str(friend).lower()}; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}}')
        m+=actor(15901,-offset,True)
        if side:
            m+=actor(kind,offset,False)
        entries[1]=('TEXTMAP',m.encode())
        entries.append(('DECORATE',UNIFORM))
        original(entries,path)
    with patch.object(arena,'pack',build):
        with scene(out,None) as game:
            yield game


def capture(out,training,blind=False):
    out.mkdir(parents=True,exist_ok=False)
    rows,frames=[],[]
    layouts=[(190,False),(230,True),(172,True),(235,False)] if training else [(210,False),(210,True),(218,False)]
    if blind:
        layouts=[(200,False),(200,True)]
    for d,brick in layouts:
        for side in ([0] if training else [0,1,-1]):
            folder=out/f'{d}-{int(brick)}-{side}'
            with uniform_stage(folder,d,side,brick) as game:
                angles=range(-30,31,2) if training else ([0,-7,7,-15,15,-23,23] if not side else [0,-5,5])
                if blind:
                    angles=[0,-9,9,-17,17,-21,21] if not side else [0,-4,4]
                for a in angles:
                    game.turn_to(-a,tol=.05)
                    game.settle()
                    yaw=game.pose()[2]
                    b=np.degrees(np.arctan2(64*side,d))
                    frames.append(game.frame())
                    rows.append(dict(distance=d,brick=brick,side=side,view=a,
                              enemy=float(arena.wrap(b-yaw)) if side else None,
                              friend=float(arena.wrap(-b-yaw))))
                    if a==0:
                        Image.fromarray(frames[-1]).save(folder/'sample.png')
            print(folder,flush=True)
    save_npz(out/'frames.npz',frames=frames)
    save_json(out/'cases.json',dict(training=training,rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--train',action='store_true')
    mode.add_argument('--blind',action='store_true')
    args=p.parse_args()
    capture(args.out,args.train,args.blind)
