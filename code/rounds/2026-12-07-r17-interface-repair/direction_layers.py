"""R18: subtype-resolved direction selectivity and causal route diagnostic.

No game labels, weight changes or learned controller. The diagnostic template
uses disjoint phases only to test whether a population contains information;
it is not used for actions. Causal arms clamp selected states, not the source graph.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import ColourConnectome,VISUAL_BASELINE,NEURAL_SUBSTEPS
from colour_controller import read_graph,DEFAULT_ROOT
import named


def paired_template(a,b):
    """Nearest-centroid separation of paired directions, held-out phase only."""
    k=a.shape[1]//2
    if k<2:return None
    c0=a[:,:k].mean(1);c1=b[:,:k].mean(1);w=c0-c1;center=(c0+c1)/2
    p=(a[:,k:]-center[:,None]).T@w;q=(b[:,k:]-center[:,None]).T@w
    return float((np.sum(p>0)+np.sum(q<0))/(len(p)+len(q)))


def preference_metrics(preferred,null):
    # Trial mean over cells, using the nonnegative activation proxy. Raw mean
    # is also retained; signed h is not a measured firing rate.
    p=preferred.mean(0);n=null.mean(0);delta=p-n
    return dict(preferred_mean=float(p.mean()),null_mean=float(n.mean()),
                preference_index=float(np.mean(delta/(p+n+1e-12))),
                preferred_gt_null_fraction=float(np.mean(delta>0)),
                paired_difference_mean=float(delta.mean()))


def run(out,phases_n=8,steps=40):
    net=ColourConnectome();a,m=read_graph(DEFAULT_ROOT)
    typ=np.asarray(m['strings']['type'])[a['neuron_type']];side=np.asarray(m['strings']['side'])[a['neuron_side']];sc=np.asarray(m['strings']['superclass'])[a['neuron_superclass']]
    t4t5=np.flatnonzero(np.isin(typ,[f'T{k}{s}' for k in (4,5) for s in 'abcd']))
    vp=np.flatnonzero(sc=='visual_projection')
    groups={'T4/T5':t4t5,'visual_projection':vp,'descending':net.dn,'VNC_motor':net.motors}
    groups.update({f'{t}_{s}':np.flatnonzero((typ==t)&(side==s)) for t in [f'T{k}{q}' for k in (4,5) for q in 'abcd'] for s in ('left','right')})
    slots={mode:named.resolve_mode(net,mode) for mode in named.MODE_SLOTS}
    phases=np.random.default_rng(11871).uniform(0,2*np.pi,phases_n)
    az=np.degrees(np.arctan2(net.directions[:,1],net.directions[:,0]));el=np.degrees(np.arcsin(np.clip(net.directions[:,2],-1,1)))
    dt=.05;speed=30.;lam=30.;mask=np.ones((phases_n,len(az)),bool)
    assert speed*dt<lam/2
    directions={'left':(az,1),'right':(az,-1),'up':(el,1),'down':(el,-1)}
    def frame(direction,t):
        coord,sgn=directions[direction];lum=VISUAL_BASELINE+.30*np.sin(2*np.pi*(coord[None,:]-sgn*speed*t*dt)/lam+phases[:,None]);return np.repeat(lum[:,:,None],3,axis=2).astype(np.float32)
    assert np.max(abs(frame('left',1)-frame('right',1)))>.1
    assert np.max(abs(frame('up',1)-frame('down',1)))>.1
    def one(direction,clamp=None):
        h=net.state(phases_n);sums={k:np.zeros((len(ids),phases_n),np.float32) for k,ids in groups.items()};positive={k:np.zeros_like(x) for k,x in sums.items() if '_' in k and k.startswith(('T4','T5'))}
        dn={k:[] for k in slots}
        # Identical static prelude for each axis, clamp from prelude onward.
        for t in range(-12,steps+1):
            rgb=frame(direction,max(0,t));drive=net.drive(rgb,visible=mask)
            for _ in range(NEURAL_SUBSTEPS):
                if clamp is not None:h[clamp]=0
                h=(1-net.alpha)*h+net.alpha*np.tanh(net.W@h+drive)
                if clamp is not None:h[clamp]=0
            if t<=0:continue
            for k,idx in groups.items():sums[k]+=h[idx]
            for k in positive:positive[k]+=np.maximum(h[groups[k]],0)
            for k,idx in slots.items():dn[k].append(h[idx['right']].sum(0,dtype=np.float64)-h[idx['left']].sum(0,dtype=np.float64))
        return {k:v/steps for k,v in sums.items()},{k:v/steps for k,v in positive.items()},{k:np.mean(v,axis=0) for k,v in dn.items()}
    outputs={}
    for d in directions:
        outputs[d]=one(d);print('normal',d,flush=True)
    subtypes={}
    for typname in [f'T{k}{q}' for k in (4,5) for q in 'abcd']:
        for s in ('left','right'):
            key=f'{typname}_{s}';letter=typname[-1]
            if letter in 'ab':
                pref=('left' if s=='left' else 'right') if letter=='a' else ('right' if s=='left' else 'left');null='right' if pref=='left' else 'left'
            else:pref='up' if letter=='c' else 'down';null='down' if pref=='up' else 'up'
            subtypes[key]=dict(cells=len(groups[key]),expected_preferred=pref,expected_null=null,**preference_metrics(outputs[pref][1][key],outputs[null][1][key]),
                               raw_signed_preferred=float(outputs[pref][0][key].mean()),raw_signed_null=float(outputs[null][0][key].mean()))
    def pair_metrics(left,right):
        groups_out={}
        for k in ('T4/T5','visual_projection','descending','VNC_motor'):
            a,b=left[0][k],right[0][k];delta=a-b;rms=float(np.sqrt(np.mean(delta**2)));den=float(np.sqrt(.5*(np.mean(a*a)+np.mean(b*b))))
            groups_out[k]=dict(cells=len(groups[k]),paired_rms=rms,relative_rms=rms/(den+1e-12),heldout_template_accuracy=paired_template(a,b))
        named_out={}
        for k in slots:
            p,q=left[2][k],right[2][k];named_out[k]=dict(left_raw_R_minus_L=float(p.mean()),right_raw_R_minus_L=float(q.mean()),paired_direction_effect=float((p-q).mean()),
                expected_sign_fraction=float((np.sum(p<0)+np.sum(q>0))/(2*phases_n)))
        return dict(layers=groups_out,named=named_out)
    arms={'normal':pair_metrics(outputs['left'],outputs['right'])}
    vertical=pair_metrics(outputs['up'],outputs['down'])['layers']
    for name,idx in [('silence_T4_T5',t4t5),('silence_visual_projection',vp)]:
        arm_left=one('left',idx);arm_right=one('right',idx);arms[name]=pair_metrics(arm_left,arm_right);print(name,flush=True)
    result=dict(graph_manifest_sha256=net.stats['graph_manifest_sha256'],training_steps=0,phases=phases_n,steps=steps,dt_scene=dt,lambda_deg=lam,speed_deg_s=speed,
                subtype_preference=subtypes,horizontal_arms=arms,vertical_layers=vertical,
                limitation='Activation proxy; test mean response, not intracellular physiology. Template is held-out information probe, not used for control; clamp is broad causal test, not unique route identification.')
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print('saved',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE/'r18_direction_layers.json');p.add_argument('--phases',type=int,default=8);p.add_argument('--steps',type=int,default=40);a=p.parse_args();run(a.output,a.phases,a.steps)
