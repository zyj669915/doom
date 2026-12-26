"""Shared game inputs, timing and scenarios. No steering logic."""
import numpy as np
from tracking_world import ROSTER

def act(g,command):
    tic=g.game.get_episode_time()
    g.act(np.array([command,0]))
    delay=5-(g.game.get_episode_time()-tic)
    if delay>0:
        g._pulse(tics=delay)


def suite():
    cases={}
    for i,k in enumerate(ROSTER):
        s=1 if i%2==0 else -1
        cases[ROSTER[k]]=dict(kind=k,side=s,yaw=18*s,ally='marine' if i%3==1 else 'blue',
                              speed=.58 if i%2 else .68,steps=36)
    cases['scanLeft']=dict(kind=3001,side=1,yaw=-75,steps=64)
    cases['scanRight']=dict(kind=3002,side=-1,yaw=75,steps=64,ally='marine')
    cases['two']=dict(kind=3001,second=3004,side=1,yaw=0,ally=None,steps=40,speed=.41)
    for ally in ('blue','marine',None):
        cases[ally or 'empty']=dict(kind=0,ally=ally,steps=44)
    cases['mixed']=dict(kind=3001,second=3004,side=-1,yaw=0,ally='blue',steps=42,speed=.48,wall='STARTAN3')
    cases['mixed2']=dict(kind=9,second=3001,side=1,yaw=0,ally='marine',steps=42,speed=.48,wall='STONE2')
    cases['control']=dict(kind=0,ally='marine',steps=44,wall='STARTAN3')
    return cases


