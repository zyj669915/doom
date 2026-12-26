"""Diagnostic only: replace real T4/T5 state trajectories with archived graded ones.

The rest of the full RNN and every connection remain unchanged. Match the
activation magnitude with non-directional flash calibration, never action labels.
This tests one seam; it is not the full CAOS hybrid or a new production model.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import ColourConnectome,VISUAL_BASELINE,NEURAL_SUBSTEPS
from colour_controller import read_graph,DEFAULT_ROOT
import named


def run(out,phases_n=4,steps=40,speed=30.,seed=11871):
    net=ColourConnectome();a,m=read_graph(DEFAULT_ROOT);typ=np.asarray(m['strings']['type'])[a['neuron_type']]
    selected=np.isin(typ,[f'T{k}{s}' for k in (4,5) for s in 'abcd'])
    with np.load(DEFAULT_ROOT/'optic_lobe_r5_net.npz',allow_pickle=True) as z:
        bias=z['bias'].astype(np.float32);tau=z['tau'].astype(np.float32);n=len(bias)
        w=csr_matrix((z['weight'].astype(np.float32),(z['target'],z['source'])),shape=(n,n));inputs=z['input_neuron'];cols=z['input_column'];neurons=z['neuron'];unitclass=z['classes'][z['unit_class']]
    gidx=np.flatnonzero(np.isin(unitclass,[f'T{k}{s}' for k in (4,5) for s in 'abcd'])&(neurons>=0));ridx=neurons[gidx]
    assert np.array_equal(typ[ridx].astype(str),unitclass[gidx].astype(str)) and len(np.unique(ridx))==len(ridx) and selected.sum()==len(ridx)
    rate=(.005/tau)[:,None];ncols=len(net.directions)
    def current(frames):
        c=np.zeros((n,len(frames)),np.float32);np.add.at(c,inputs,frames[:,cols].T);return c
    def graded(h,frames):
        c=current(frames)
        for _ in range(10):h=h+rate*(-h+bias[:,None]+w@np.maximum(h,0)+c)
        if not np.isfinite(h).all():raise RuntimeError('graded state not finite')
        return h
    def rgb(delta):return np.repeat(np.clip(VISUAL_BASELINE+delta,0,1)[:,:,None],3,axis=2).astype(np.float32)
    grey=bias[:,None].copy();const=np.full((1,ncols),.5,np.float32)
    for _ in range(20):grey=graded(grey,const)
    base=np.maximum(grey[gidx],0)
    # Match scale from uniform flashes only, no direction or target labels.
    flash=np.broadcast_to(np.array([-.20,.20],np.float32)[:,None],(2,ncols));g=np.repeat(grey,2,axis=1);h=net.state(2)
    for _ in range(12):g=graded(g,.5+flash);h=net.step_rgb(rgb(flash),h,steps=NEURAL_SUBSTEPS)
    gd=np.maximum(g[gidx],0)-base;rms_g=float(np.sqrt(np.mean(gd**2)));rms_r=float(np.sqrt(np.mean(h[ridx]**2)));scale=rms_r/max(rms_g,1e-12)
    if not np.isfinite(scale) or scale<=0:raise RuntimeError('Degenerate flash scale')
    if not 0<speed*.05<15:raise ValueError('Stimulus would alias or not move')
    phases=np.random.default_rng(seed).uniform(0,2*np.pi,phases_n);az=np.degrees(np.arctan2(net.directions[:,1],net.directions[:,0]));slots={mode:named.resolve_mode(net,mode) for mode in named.MODE_SLOTS}
    def simulate(direction,hybrid):
        h=net.state(phases_n);g=np.repeat(grey,phases_n,axis=1);diffs={m:[] for m in slots};dn=np.zeros((len(net.dn),phases_n),np.float64)
        for t in range(-12,steps+1):
            delta=.30*np.sin(2*np.pi*(az[None,:]-direction*speed*.05*max(0,t))/30+phases[:,None]);drive=net.drive(rgb(delta))
            if hybrid:
                g=graded(g,(.5+delta).astype(np.float32));proxy=np.clip((np.maximum(g[gidx],0)-base)*scale,-1,1)
            for _ in range(NEURAL_SUBSTEPS):
                if hybrid:h[ridx]=proxy
                h=(1-net.alpha)*h+net.alpha*np.tanh(net.W@h+drive)
                if hybrid:h[ridx]=proxy
            if t>0:
                dn+=h[net.dn]
                for mode,idx in slots.items():diffs[mode].append(h[idx['right']].sum(0,dtype=np.float64)-h[idx['left']].sum(0,dtype=np.float64))
        return {m:np.mean(x,axis=0) for m,x in diffs.items()},dn/steps
    arms={}
    for name,enabled in [('normal_RNN',False),('graded_T4_T5_replacement',True)]:
        left,ld=simulate(1,enabled);right,rd=simulate(-1,enabled)
        arms[name]=dict(dn_paired_rms=float(np.sqrt(np.mean((ld-rd)**2))),modes={m:dict(left_raw_R_minus_L=float(left[m].mean()),right_raw_R_minus_L=float(right[m].mean()),paired_effect=float(np.mean(left[m]-right[m])),expected_sign_fraction=float((np.sum(left[m]<0)+np.sum(right[m]>0))/(2*phases_n))) for m in slots})
        print(name,arms[name],flush=True)
    result=dict(replaced_real_cells=len(ridx),flash_rms_graded=rms_g,flash_rms_RNN=rms_r,transfer_scale=scale,training_steps=0,phases=phases_n,steps=steps,speed_deg_s=speed,phase_seed=seed,arms=arms,scope='diagnostic clamp T4/T5 only; no new edges, no production change, no claim of realistic graded to RNN transfer')
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'r18_hybrid_direction.json');p.add_argument('--phases',type=int,default=4);p.add_argument('--steps',type=int,default=40);p.add_argument('--speed',type=float,default=30.);p.add_argument('--seed',type=int,default=11871);a=p.parse_args();run(a.output,a.phases,a.steps,a.speed,a.seed)
