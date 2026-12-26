"""Local two-hop synapse refinement on short sequences, with fixed motor decoder."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from PIL import Image
from static_enemy import (ColourConnectome, StaticTurnRuntime, SCALE, groups, project, contrast_input,
                          apply_checkpoint, load_npz, save_json, save_npz, read_json, NEURAL_SUBSTEPS)
from exam_enemy import CASES


def sequences():
    # Each sequence is in camera order. Do not reset the brain between its frames.
    for folder in ('r26-near','r26-train'):
        root=Path('runs')/folder
        labels=read_json(root/'labels.json')
        z=load_npz(root/'frames.npz')
        for case,(e,b,room) in CASES.items():
            index=[i for i,c in enumerate(labels) if c['case']==case]
            order=[0,0,0,1,2,3,4,5,6,6,6,7,7,5,5,6] if e else [0]*10+[1,1,2,2,0,0]
            yield [(z['frames'][index[j]],labels[index[j]]['error']) for j in order]
    for folder in ('r26-exam','r26-combined-game'):
        root=Path('runs')/folder
        trials=read_json(root/'report.json')['trials']
        for case,t in trials.items():
            yield [(np.array(Image.open(root/case/f'{j:03}.png')),r['before'] if t['enemy'] else None)
                   for j,r in enumerate(t['rows'][:16])]


def trajectories(folder):
    root=Path(folder)
    if (root/'labels.json').exists():
        data=load_npz(root/'frames.npz')
        labels=read_json(root/'labels.json')
        for case,(e,b,room) in CASES.items():
            ix=[i for i,c in enumerate(labels) if c['case']==case]
            order=[0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,6,6,6] if e else [0]*20
            yield [(data['frames'][ix[i]],labels[ix[i]]['error']) for i in order]
        return
    trials=read_json(root/'report.json')['trials']
    if not trials.keys()==CASES.keys():
        raise ValueError('Need all scenes')
    for case,t in trials.items():
        if not t['enemy']:
            # Suppress persistent bias on fixed negatives before it moves the camera.
            indices=[0]*20
        else:
            indices=list(range(0,40,2))
        yield [(np.array(Image.open(root/case/f'{j:03}.png')),t['rows'][j]['before'] if t['enemy'] else None)
               for j in indices]


def collect(out,base,folders=None):
    out.mkdir(parents=True,exist_ok=False)
    net=ColourConnectome()
    rt=StaticTurnRuntime(net,SCALE)
    ids=groups(net,rt)
    dst=ids['DNa02']
    # Keep original incoming weights for a single combined checkpoint.
    old=load_npz(base)
    apply_checkpoint(net,base)
    direct=np.isin(old['target'],dst)
    if folders and (direct.all() or np.any(np.diff(direct.astype(int))>0)):
        raise ValueError('Refinement requires a combined checkpoint with direct edges first')
    if not folders and not direct.all():
        raise ValueError('First pass needs a direct-only checkpoint')
    mid=np.unique(old['source'][direct])
    diff=(net.W[dst[0],mid].toarray()-net.W[dst[1],mid].toarray()).ravel()/SCALE
    edges=net.W[mid].tocoo()
    keep=np.isin(edges.col,np.r_[ids['VP'],ids['central']])
    idx=edges.row[keep]
    src=edges.col[keep]
    orig=edges.data[keep]
    eff=(orig*diff[idx]).astype(np.float32)
    # Select by path strength only. No target or side labels.
    take=np.argsort(-abs(eff))[:16000]
    idx,src,orig,eff=[v[take] for v in (idx,src,orig,eff)]
    print('upstream edges',len(eff))
    if folders:
        idx=np.searchsorted(mid,old['target'][~direct])
        assert np.array_equal(mid[idx],old['target'][~direct])
        src=old['source'][~direct]
        orig=old['original'][~direct]
        eff=(orig*diff[idx]).astype(np.float32)
        seq=[s for folder in folders for s in trajectories(folder)]
    else:
        seq=list(sequences())
    all_j,all_y,all_a=[],[],[]
    for start in range(0,len(seq),10):
        batch=seq[start:start+10]
        n=len(batch)
        h=net.state(n)
        g=np.repeat(rt.grey,n,axis=1)
        neutral=rt.grey.copy()
        alpha=net.alpha
        j1=np.zeros((len(src),n),np.float32)
        j2=j1.copy()
        for step,items in enumerate(zip(*batch)):
            rgb,mask=map(np.stack,zip(*(project(net,f,120) for f,_ in items)))
            drive=net.drive(rgb,visible=mask)
            lum=contrast_input(rgb,mask)
            g=rt._advance(g,lum)
            neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
            proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
            for _ in range(NEURAL_SUBSTEPS):
                h[rt.ridx]=proxy
                z=np.tanh(net.W@h+drive)
                # Local derivative retaining integration at both cells, freezing longer paths.
                j2=(1-alpha)*j2+alpha*j1
                j1=(1-alpha)*j1+alpha*(1-z[mid[idx]]**2)*h[src]*eff[:,None]
                h=(1-alpha)*h+alpha*z
            all_j.append(j2.T.copy())
            all_y.append((h[dst[0]]-h[dst[1]])/SCALE)
            all_a.extend(e if e is not None else np.nan for _,e in items)
        print(start,flush=True)
    save_npz(out/'cache.npz',jac=np.concatenate(all_j),turn=np.concatenate(all_y),angle=all_a,
             target=mid[idx],source=src,original=orig)
    save_json(out/'base.json',dict(base=str(base),folders=folders))


def fit(out,name,penalty=30,ridge=.00002,rate=1.):
    z=load_npz(out/'cache.npz')
    old=load_npz(Path(read_json(out/'base.json')['base']))
    x=z['angle']
    blank=np.isnan(x)
    y=.145*np.tanh(np.nan_to_num(x)/5)
    weights=np.where(blank,penalty,np.where(abs(x)<2,3,1))
    refining=bool(read_json(out/'base.json').get('folders'))
    initial=np.ones(z['jac'].shape[1])
    if refining:
        initial=old['gain'][-len(initial):]
        t=(np.arange(len(x))//10)%20
        weights[blank]*=np.where(t[blank]<3,.01,np.where(t[blank]<8,.1,1))
        weights[~blank]*=np.where(t[~blank]<2,.1,1)
        y=.112*np.tanh(np.nan_to_num(x)/4)
    a=z['jac']*np.sqrt(weights[:,None])
    b=(z['turn']-y)*np.sqrt(weights)
    # Box-constrained ridge, solve the small sample-space dual.
    def objective(u):
        p=a.T@u
        d=np.clip(-p,.1-initial,4-initial)
        return .5*ridge*(u@u)-u@b-(p@d+.5*(d@d)),ridge*u-b-a@d
    sol=minimize(objective,np.zeros(len(y)),jac=True,method='L-BFGS-B',
                 options=dict(maxiter=900,ftol=1e-11,maxcor=24))
    d=np.clip(-(a.T@sol.x),.1-initial,4-initial)
    d*=rate
    pred=z['turn']+z['jac']@d
    info=dict(status=str(sol.message),iterations=int(sol.nit),penalty=penalty,ridge=ridge,rate=rate,
              rms=float(np.sqrt(np.mean((pred-y)**2))),blank=float(np.sqrt(np.mean(pred[blank]**2))),
              peak=float(np.max(np.abs(d))))
    print(info)
    save_json(out/(name+'.json'),info)
    if refining:
        old['gain'][-len(d):]=np.clip(initial+d,.1,4)
        save_npz(out/(name+'.npz'),**old)
        return
    save_npz(out/(name+'.npz'),gain=np.r_[old['gain'],1+d],
             **{k:np.r_[old[k],z[k]] for k in ('target','source','original')})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--base',type=Path,default=Path('runs/r26-combined/edges.npz'))
    p.add_argument('--name',default='edges')
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--folders',nargs='+')
    p.add_argument('--penalty',type=float,default=30)
    p.add_argument('--ridge',type=float,default=.00002)
    p.add_argument('--rate',type=float,default=1.)
    args=p.parse_args()
    if not 0 < args.rate <= 1:
        p.error('rate must be in (0,1]')
    if not args.reuse:
        collect(args.out,args.base,args.folders)
    fit(args.out,args.name,args.penalty,args.ridge,args.rate)
