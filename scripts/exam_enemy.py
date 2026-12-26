"""R26: paired rendered distractors and closed-loop tests. No labels in controller."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from static_enemy import (arena, scene, project, SCALE, StaticTurnRuntime, ColourConnectome,
                          apply_checkpoint, save_json, save_npz)

from enemy_cases import CASES


def decorate(entries, path, x, y, room, pack):
    entries = list(entries)
    m = entries[1][1].decode()
    if room:
        m = m.replace('R14WALL','BRICK7').replace('texturefloor="R14BASE"','texturefloor="FLOOR4_8"')
    if y:
        # CCW winding gives the outer room the front side of each lower wall.
        v, s = m.count('vertex {'), m.count('sidedef {')
        m += '\nsector {heightfloor=48; heightceiling=128; texturefloor="FLAT5_2"; textureceiling="R14BASE"; lightlevel=255;}'
        for a,b in [(-24,-24),(24,-24),(24,24),(-24,24)]:
            m += f'\nvertex {{x={x+a}.0; y={y+b}.0;}}'
        for j in range(4):
            m += '\nsidedef {sector=0; texturebottom="CRATE1";}\nsidedef {sector=1;}'
            m += f'\nlinedef {{v1={v+j}; v2={v+(j+1)%4}; sidefront={s+2*j}; sideback={s+2*j+1}; twosided=true; blocking=true;}}'
    entries[1] = ('TEXTMAP',m.encode())
    pack(entries,path)


@contextmanager
def level(out, case, distance, offset):
    e,b,room = CASES[case]
    x = 48+distance
    pack = arena.pack
    with patch.object(arena,'pack',lambda entries,path: decorate(entries,path,x,b*offset,room,pack)):
        with scene(out/case,(x,e*offset) if e else None) as game:
            yield game


def collect(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    frames, labels = [], []
    for case in (['singleL','singleR','boxL','boxR'] if args.paired else CASES):
        e,b,room=CASES[case]
        goal=np.degrees(np.arctan2(e*args.offset,args.distance))
        with level(out,case,args.distance,args.offset) as game:
            angles = [0,3,6,9,12,14,16,18,21] if e else [0,-1,1,-4,4]
            if args.paired:
                angles = list(range(-10,16))
            for yaw in angles:
                game.turn_to(yaw*((e or b) if args.paired else (e or 1)),tol=.05)
                game.settle()
                a=float(arena.wrap(game.pose()[2]))
                labels.append(dict(case=case,yaw=a,error=goal-a if e else None))
                frames.append(game.frame())
                fov=game.camera()[5]
        print(case,len(frames),flush=True)
    save_npz(out/'frames.npz',frames=frames,fov=fov)
    save_json(out/'labels.json',labels)


def run(args):
    net = ColourConnectome()
    if args.checkpoint:
        apply_checkpoint(net,args.checkpoint)
    rt = StaticTurnRuntime(net,SCALE)
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    trials = {}
    cases = args.cases or list(CASES)
    for case in cases:
        e,b,room = CASES[case]
        rows = []
        rt.reset()
        with level(out,case,args.distance,args.offset) as game:
            start = game.pose()[2]
            goal = np.degrees(np.arctan2(e*args.offset,args.distance)) if e else start
            for i in range(args.steps):
                frame = game.frame()
                Image.fromarray(frame).save(out/case/f'{i:03}.png')
                rgb,mask = project(net,frame,game.camera()[5])
                before = game.pose()[2]
                turn = rt.step(rgb,mask)['turn']
                game.act(np.array([turn,0]))
                after = game.pose()[2]
                rows.append(dict(before=float(arena.wrap(goal-before)),after=float(arena.wrap(goal-after)),
                                 turn=turn,dyaw=float(arena.wrap(after-before))))
            Image.fromarray(game.frame()).save(out/case/f'{args.steps:03}.png')
        errors = np.abs([r['after'] for r in rows])
        passed = len(rows)>=5 and max(errors[-5:] if e else errors)<=2
        trials[case] = dict(rows=rows,passed=bool(passed),enemy=e,box=b,room=room)
        print(case,passed, np.round([r['after'] for r in rows],2),flush=True)
        save_json(out/'report.json',dict(trials=trials,checkpoint=str(args.checkpoint),steps=args.steps,
                  distance=args.distance,offset=args.offset,complete=len(trials)==len(cases),
                  passed=args.steps==40 and set(trials)==set(CASES) and all(t['passed'] for t in trials.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--checkpoint',type=Path,default=Path('runs/r25-fine/fine.npz'))
    p.add_argument('--distance',type=int,default=160)
    p.add_argument('--offset',type=int,default=44)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--cases',choices=CASES,nargs='+')
    p.add_argument('--collect',action='store_true')
    p.add_argument('--paired',action='store_true',help='collect matched isolated object views')
    args=p.parse_args()
    if args.steps<1 or not 64<=args.distance<=300 or not 25<=args.offset<=220:
        p.error('Require positive steps, distance 64..300 and offset 25..220')
    if args.cases and len(set(args.cases))!=len(args.cases):
        p.error('Duplicate cases')
    if args.paired and not args.collect:
        p.error('--paired requires --collect')
    (collect if args.collect else run)(args)

