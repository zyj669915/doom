"""Joint equilibrium training on real views with image-specific gradients."""
from aim_exact import *

def joint(out,base,rounds):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    data,names,x=readsets([Path('runs/r34-center-data'),Path('runs/r34-flanks')])
    idx=np.load('runs/r34-f/calib.npz')['idx']
    neg=np.array([n not in ROSTER.values() for n in names])
    center=abs(x)<1.26
    flank=(abs(x)>2)&~neg
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    selected,local=np.unique(src[idx],return_inverse=True)
    t=negative()
    h=None;log=[]
    save_json(out/'params.json',dict(base=str(base),labels=list(zip(names,x.tolist()))))
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,23 if i==0 else 12)
        onset,dv,history=forward(net,rt,dst,t,selected)
        r=y*np.sign(x)
        print('score',i,np.round(np.percentile(abs(y[center]),[50,90,100]),4),'weak',sum(flank&(r<.35)),
              'wrong',sum(flank&(r<0)),'peak',np.round(abs(onset.cumsum(0)).max(0),3),'last',np.round(onset[-1],4),flush=True)
        log.append(dict(turn=y.tolist(),controls=onset.tolist()))
        save_json(out/'iterations.json',log)
        if i==rounds:break
        if i==0:
            jac=exact(net,rt,dst,raw,idx,tar,h)
            np.save(out/'jac.npy',jac)
            print('jac',jac.shape,time.strftime('%T'),flush=True)
        e=adjoint(net,rt,dst,dv)[tar[idx]]*raw.data[idx,None]
        j=response_jac(np.stack(history),local,e).T.reshape(18,6,-1)
        blocks=[(0,1),(1,3),(3,6),(6,12),(12,18)]
        controls=np.concatenate([onset[a:b].mean(0) for a,b in blocks])
        A=np.concatenate([jac]+[j[a:b].mean(0) for a,b in blocks])
        lower=np.minimum(1.02,np.maximum(0,(abs(x)-1.12)*.33))
        upper=np.minimum(2.12,np.maximum(.04,(abs(x)-1.1)*.64))
        target=np.sign(x)*np.clip(r,lower,upper)
        target[center|neg]=0.
        goal=np.r_[target-y,-controls]
        weight=np.r_[np.where(neg,.001,np.where(center,22.,np.where(r<lower,1.0,.07))),np.full(len(controls),90.)]
        delta=fit(A,goal,weight,current[idx],.0003,.085,120)
        print('delta',np.linalg.norm(delta),'predicted',np.mean(abs((y+jac@delta)[center])),flush=True)
        current[idx]+=.72*delta
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])
if __name__=='__main__':joint(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
