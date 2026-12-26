"""Static Freedoom 2 actor roster, observation capture and held-out evaluation."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import argparse
import numpy as np
from PIL import Image
from static_enemy import arena,scene,save_npz,save_json

ROSTER={3001:'DoomImp',3002:'Demon',3003:'BaronOfHell',3004:'Zombieman',3005:'Cacodemon',
        3006:'LostSoul',9:'ShotgunGuy',58:'Spectre',64:'Archvile',65:'ChaingunGuy',
        66:'Revenant',67:'Fatso',68:'Arachnotron',69:'HellKnight',71:'PainElemental',
        16:'Cyberdemon',7:'SpiderMastermind'}
ALLY=9104


@contextmanager
def stage(out,kind,dist,offset=0,friend=False,room=False,other=False):
    pack=arena.pack
    def build(entries,path):
        entries=list(entries)
        m=entries[1][1].decode()
        if room:
            m=m.replace('R14WALL','BRICK7').replace('texturefloor="R14BASE"','texturefloor="FLOOR4_8"')
        def actor(k,x,y,friendly):
            return (f'\nthing {{x={x}.0; y={y}.0; angle=180; type={k}; dormant=true; '
                    f'friend={str(friendly).lower()}; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}}')
        if kind:
            m+=actor(kind,48+dist,offset,friend)
        if other:
            m+=actor(ALLY,48+dist,-offset,True)
        entries[1]=('TEXTMAP',m.encode())
        pack(entries,path)
    with patch.object(arena,'pack',build):
        with scene(out,None) as game:
            yield game


def capture(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    for kind in [0,ALLY,3001,58,7]+[k for k in ROSTER if k not in (3001,58,7)]+[-3001]:
        frames,angles=[],[]
        mixed=args.mixed and kind in ROSTER
        offset=args.side*(87 if kind==7 else 64) if mixed else 0
        with stage(out/str(kind),abs(kind),args.distance,offset,friend=kind in (ALLY,-3001),room=args.room,other=mixed) as game:
            sweep=(5,) if args.mixed else (7,15,23)
            for angle in [0]+[i*s for i in (sweep if args.test else range(2,31,2)) for s in (-1,1)]:
                game.turn_to(-angle,tol=.05)
                game.settle()
                frames.append(game.frame())
                angles.append(float(arena.wrap(np.degrees(np.arctan2(offset,args.distance))-game.pose()[2])))
            Image.fromarray(frames[0]).save(out/f'{kind}.png')
            print(kind,frames[0].min(),frames[0].max(),flush=True)
            save_npz(out/f'{kind}.npz',frames=frames,angles=angles,fov=game.camera()[5])
    save_json(out/'config.json',dict(distance=args.distance,room=args.room,roster=ROSTER,friend=ALLY,mixed=args.mixed,test=args.test,side=args.side))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--distance',type=int,default=190)
    p.add_argument('--room',action='store_true')
    p.add_argument('--test',action='store_true')
    p.add_argument('--mixed',action='store_true')
    p.add_argument('--side',type=int,default=1,choices=(-1,1))
    capture(p.parse_args())
