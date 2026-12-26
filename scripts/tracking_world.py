"""R30 ViZDoom motion fixtures. Ground truth functions are reserved for logging."""
from contextlib import contextmanager
from unittest.mock import patch
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from team_uniform import UNIFORM
from roster import ROSTER,arena,scene,save_json,save_npz

SPRITE=dict(zip(ROSTER,'TROO SARG BOSS POSS HEAD SKUL SPOS SARG VILE CPOS SKEL FATT BSPI BOS2 PAIN CYBR SPID'.split()))


def mobile(name,num,base,spr,speed,half):
    # Lateral shuttle. Retain the front pose to isolate translation from animation.
    lines=[f'actor {name} : {base} {num}', '{', '+NOGRAVITY', 'States', '{', 'Spawn:', f'{spr} A 1']
    for sign in (1,-1):
        for _ in range(half):
            lines.extend([f'{spr} A 0 A_ScaleVelocity(0)', f'{spr} A 1 A_ChangeVelocity(0,{sign*speed:.5f},0)'])
    return '\n'.join(lines+['Loop','}','}',''])


@contextmanager
def world(folder,kind,side=1,distance=210,speed=.62,ally='blue',yaw=0,second=None,half=152,wall='BRICK7'):
    pack=arena.pack
    engine=arena.vzd.DoomGame
    def instrument():
        g=engine()
        g.set_objects_info_enabled(True)
        return g
    def build(entries,path):
        entries=list(entries)
        m=entries[1][1].decode().replace('R14WALL',wall).replace('texturefloor="R14BASE"','texturefloor="FLOOR4_8"')
        m=m.replace('angle=0; type=1;',f'angle={yaw%360}; type=1;')
        # Extend the back wall to fit the largest monster.
        m=m.replace('x=384.0;', 'x=480.0;') if kind==7 else m
        dec=UNIFORM.decode()
        def thing(t,x,y,f=False):
            return (f'\nthing {{x={x}.0; y={y}.0; angle=180; type={t}; friend={str(f).lower()}; '
                    'skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}')
        amplitude=round(speed*half/2)
        if kind:
            dec+=mobile('R30Mover',15911,ROSTER[kind],SPRITE[kind],-side*speed,half)
            m+=thing(15911,48+distance,side*(amplitude+(48 if second else 0)))
        if second:
            dec+=mobile('R30Second',15912,ROSTER[second],SPRITE[second],side*speed,half)
            m+=thing(15912,48+distance,-side*(amplitude+48))
        if ally:
            base,spr=('CyanAlly','TROO') if ally=='blue' else ('MarinePistol','PLAY')
            dec+=mobile('R30Friend',15913,base,spr,side*.45,half)
            separation=185 if kind==7 else 148 if kind in (68,67,16) else 112
            if second:
                separation=150
            m+=thing(15913,48+distance,-side*(round(.45*half/2)+(separation if kind else 0)),True)
        entries[1]=('TEXTMAP',m.encode())
        entries.append(('DECORATE',dec.encode()))
        pack(entries,path)
    with patch.object(arena,'pack',build),patch.object(arena.vzd,'DoomGame',instrument):
        with scene(folder,None) as g:
            yield g


def truth(game):
    px,py,yaw,_=game.pose()
    rows={}
    for o in game.game.get_state().objects:
        if o.name.startswith('R30'):
            bearing=np.degrees(np.arctan2(o.position_y-py,o.position_x-px))
            rows[o.name]=dict(x=float(o.position_x),y=float(o.position_y),bearing=float(bearing),
                              error=float(arena.wrap(bearing-yaw)))
    return dict(yaw=float(yaw),tic=game.game.get_episode_time(),actors=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    args=p.parse_args()
    with world(args.out,3001,yaw=18) as g:
        for i in range(6):
            print(truth(g),flush=True)
            Image.fromarray(g.frame()).save(args.out/f'{i}.png')
            g._pulse(tics=40)
