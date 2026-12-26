"""Archived R5 graded optic-lobe comparator, separate from the RNN production path.

Reuses the saved MaleCNS/FlyVis-parameterized lobe and its declared Euler model.
It is not a replacement of the current network, or a full CNS result.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'));sys.path.insert(0,str(HERE.parent/'2026-12-06-doom-vision-r14'))
from colour_controller import read_graph,DEFAULT_ROOT
from controller import eye_directions
from direction_layers import preference_metrics


def run(out,phases_n=4,steps=40):
    a,m=read_graph(DEFAULT_ROOT);side=np.asarray(m['strings']['side'])[a['neuron_side']]
    path=DEFAULT_ROOT/'optic_lobe_r5_net.npz'
    with np.load(path,allow_pickle=True) as z:
        bias=z['bias'].astype(np.float32);tau=z['tau'].astype(np.float32);n=len(bias)
        w=csr_matrix((z['weight'].astype(np.float32),(z['target'],z['source'])),shape=(n,n))
        inputs=z['input_neuron'];cols=z['input_column'];unitclass=z['classes'][z['unit_class']];neurons=z['neuron'];ncols=int(z['n_columns'])
    ns=np.full(n,'unknown',dtype='<U8');valid=neurons>=0;ns[valid]=side[neurons[valid]]
    groups={f'{name}_{s}':np.flatnonzero((unitclass==name)&(ns==s)) for name in [f'T{k}{q}' for k in (4,5) for q in 'abcd'] for s in ('left','right')}
    directions=eye_directions(DEFAULT_ROOT,ncols);az=np.degrees(np.arctan2(directions[:,1],directions[:,0]));el=np.degrees(np.arcsin(np.clip(directions[:,2],-1,1)))
    phases=np.random.default_rng(11871).uniform(0,2*np.pi,phases_n);dt=.005;sub=10;rate=(dt/tau)[:,None]
    def current(frames):
        c=np.zeros((n,len(frames)),np.float32);np.add.at(c,inputs,frames[:,cols].T);return c
    def advance(h,c):
        for _ in range(sub):h=h+rate*(-h+bias[:,None]+w@np.maximum(h,0)+c)
        return h
    h=bias[:,None].copy();neutral=current(np.full((1,ncols),.5,np.float32))
    for _ in range(20):h=advance(h,neutral)
    grey=h.copy();outcomes={}
    for key,coord,sgn in [('left',az,1),('right',az,-1),('up',el,1),('down',el,-1)]:
        h=np.repeat(grey,phases_n,axis=1);pools={g:np.zeros((len(idx),phases_n),np.float32) for g,idx in groups.items()}
        for t in range(-12,steps+1):
            frame=.5+.30*np.sin(2*np.pi*(coord[None,:]-sgn*30*max(0,t)*.05)/30+phases[:,None]);h=advance(h,current(frame.astype(np.float32)))
            if not np.isfinite(h).all() or np.max(abs(h))>1e4:raise RuntimeError('Archived graded model diverged')
            if t>0:
                for g,idx in groups.items():pools[g]+=np.maximum(h[idx],0)
        outcomes[key]={g:v/steps for g,v in pools.items()};print('graded',key,flush=True)
    subtypes={}
    for g,idx in groups.items():
        name,s=g.split('_');l=name[-1]
        if l in 'ab':pref=('left' if s=='left' else 'right') if l=='a' else ('right' if s=='left' else 'left');null='right' if pref=='left' else 'left'
        else:pref='up' if l=='c' else 'down';null='down' if pref=='up' else 'up'
        subtypes[g]=dict(cells=len(idx),expected_preferred=pref,expected_null=null,**preference_metrics(outcomes[pref][g],outcomes[null][g]))
    result=dict(model='archived R5 graded lobe, FlyVis parameter transfer',training_steps=0,phases=phases_n,steps=steps,dt=.005,stimulus_dt=.05,subtypes=subtypes,scope='optic lobe only; not full CNS; receptor input and baseline differ from RNN')
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'r18_graded_direction.json');p.add_argument('--phases',type=int,default=4);p.add_argument('--steps',type=int,default=40);a=p.parse_args();run(a.output,a.phases,a.steps)
