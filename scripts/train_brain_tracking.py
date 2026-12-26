"""Local synaptic sensitivities, using only existing edges. Labels are used offline."""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from static_enemy import (ColourConnectome,StaticTurnRuntime,SCALE,groups,contrast_input,project,
                          apply_checkpoint,NEURAL_SUBSTEPS,load_npz,save_npz,read_json,save_json)

def samples(paths):
    for path in paths:
        if (path/'motion.npz').exists():
            z=load_npz(path/'motion.npz')['frames']
            labels=read_json(path/'labels.json')
            for i in range(0,len(z),36):
                yield [(f,r['angle'],r['drift']) for f,r in zip(z[i:i+36],labels[i:i+36])]
        else:
            d=read_json(path/'report.json')
            k=d['summary'].get('target')
            seq=[]
            for f,r in zip(load_npz(path/'frames.npz')['frames'],d['rows']):
                a=r['before']['actors'].get(k)
                seq.append((f,a['error'] if a else None,r['after']['actors'][k]['bearing']-a['bearing'] if a else None))
            yield seq[:36]

def collect(base,paths,out,sequences=None):
    net=ColourConnectome()
    rt=StaticTurnRuntime(net,SCALE)
    dst=groups(net,rt)['DNa02']
    old=load_npz(base)
    apply_checkpoint(net,base)
    direct=np.isin(old['target'],dst)
    assert np.all(direct[:direct.sum()])
    src=old['source'][~direct]
    mid=old['target'][~direct]
    unique,idx=np.unique(mid,return_inverse=True)
    diff=(net.W[dst[0],unique].toarray()-net.W[dst[1],unique].toarray()).ravel()/SCALE
    eff=(old['original'][~direct]*diff[idx]).astype(np.float32)
    ds=old['source'][direct]
    dt=old['target'][direct]
    de=(old['original'][direct]*np.where(dt==dst[0],1,-1)/SCALE).astype(np.float32)
    seq=list(samples(paths)) if sequences is None else sequences
    n=len(seq)
    h=net.state(n)
    g=np.repeat(rt.grey,n,axis=1)
    neutral=rt.grey.copy()
    alpha=net.alpha
    j1=np.zeros((len(src),n),np.float32)
    j2=j1.copy()
    jd=np.zeros((len(ds),n),np.float32)
    J=[];T=[];E=[];V=[]
    for i,items in enumerate(zip(*seq)):
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f,e,v in items)))
        drive=net.drive(rgb,visible=mask)
        lum=contrast_input(rgb,mask)
        g=rt._advance(g,lum)
        neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        for _ in range(NEURAL_SUBSTEPS):
            h[rt.ridx]=proxy
            z=np.tanh(net.W@h+drive)
            jd=(1-alpha)*jd+alpha*(1-z[dt]**2)*h[ds]*de[:,None]
            j2=(1-alpha)*j2+alpha*j1
            j1=(1-alpha)*j1+alpha*(1-z[mid]**2)*h[src]*eff[:,None]
            h=(1-alpha)*h+alpha*z
        J.append(np.vstack((jd,j2)).T)
        T.append((h[dst[0]]-h[dst[1]])/SCALE)
        E.extend(e if e is not None else np.nan for _,e,v in items)
        V.extend(v or 0 for _,e,v in items)
        if i%5==0: print(i,n,flush=True)
    save_npz(out/'local.npz',jac=np.concatenate(J),turn=np.concatenate(T),error=E,velocity=V,n=n)
    save_json(out/'training.json',dict(base=str(base),paths=list(map(str,paths))))

def fit(out,name,ridge,rate,freeze=0):
    old=load_npz(Path(read_json(out/'training.json')['base']))
    z=load_npz(out/'local.npz')
    x=z['error']
    t=np.arange(len(x))//int(z['n'])
    blank=np.isnan(x)
    y=np.where(blank,0,.155*np.tanh(x/5)+.060*z['velocity'])
    weight=np.where(blank,6.,np.where(abs(x)<3,2.,1.))*np.where(t<2,.05,1.)
    a=np.ascontiguousarray(z['jac']*np.sqrt(weight[:,None]),dtype=np.float32)
    a[:,:freeze]=0
    b=(z['turn']-y)*np.sqrt(weight)
    initial=old['gain'].astype(np.float32)
    def loss(u):
        p=a.T@u.astype(np.float32)
        d=np.clip(-p,.1-initial,4-initial)
        return .5*ridge*(u@u)-u@b-(p@d+.5*(d@d)),ridge*u-b-a@d
    sol=minimize(loss,np.zeros(len(y)),jac=True,method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-10))
    d=rate*np.clip(-(a.T@sol.x),.1-initial,4-initial)
    pred=z['turn']+z['jac']@d
    old['gain']=np.clip(initial+d,.1,4)
    save_npz(out/(name+'.npz'),**old)
    info=dict(freeze=freeze,ridge=ridge,rate=rate,count=len(x),edges=len(d),rms_before=float(np.mean((z['turn']-y)**2)**.5),
              estimated_rms=float(np.mean((pred-y)**2)**.5),iterations=int(sol.nit))
    print(info)
    save_json(out/(name+'.json'),info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--base',type=Path,default=Path('runs/r27-c/half.npz'))
    p.add_argument('--paths',type=Path,nargs='+')
    p.add_argument('--ridge',type=float,default=1e-5)
    p.add_argument('--rate',type=float,default=1.)
    p.add_argument('--freeze',type=int,default=0)
    p.add_argument('--name',default='brain')
    args=p.parse_args()
    if args.paths:
        args.out.mkdir(parents=True,exist_ok=False)
        collect(args.base,args.paths,args.out)
    fit(args.out,args.name,args.ridge,args.rate,args.freeze)

