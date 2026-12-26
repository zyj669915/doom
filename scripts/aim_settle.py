"""Braking and no-target loss on recurrent neural states, with approach-angle anchors."""
from brake_fit import *

def negative():
    d=clips(Path('runs/r34-teacher'))
    return {k:(a[:18,:,-6:] if k=='proxy' else a[:18,-6:]) for k,a in d.items() if k in ('proxy','rgb','mask')}

def distill(out,base,rounds):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    data,names,angle=readsets([Path('runs/r34-center-data')])
    t=negative()
    src=raw.indices
    tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    h=None
    off=np.abs(angle)>3
    center=(np.abs(angle)<1.19)&~off
    target=np.sign(angle)*np.clip((np.abs(angle)-1.2)*.35,0,.38)
    target[off]=0
    save_json(out/'config.json',dict(labels=list(zip(names,angle.tolist())),base=str(base),goal=target.tolist()))
    info=[]
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,22 if i==0 else 12)
        onset,dv,_=forward(net,rt,dst,t)
        print('score',i,np.round(np.percentile(abs(y[center]),[50,90,100]),4),
              'neg',np.round(y[off],4),'start peak',np.round(np.max(abs(np.cumsum(onset,axis=0)),axis=0),2),flush=True)
        info.append(dict(turn=y.tolist(),controls=onset.tolist()))
        save_json(out/'iterations.json',info)
        if i==rounds: break
        effect=adjoint(net,rt,dst,deriv).sum(1)
        var=np.mean([np.std(z,axis=1) for z in h],axis=0)
        idx=np.argpartition(-(np.abs(effect[tar]*raw.data)*var[src]),82000)[:82000]
        jac=np.concatenate([z[src[idx]].T for z in h])*(effect[tar[idx]]*raw.data[idx])
        selected,local=np.unique(src[idx],return_inverse=True)
        _,_,history=forward(net,rt,dst,t,selected)
        e=adjoint(net,rt,dst,dv)[tar[idx]]*raw.data[idx,None]
        j=response_jac(np.stack(history),local,e).T.reshape(18,6,-1)
        blocks=[(0,2),(2,5),(5,10),(10,18)]
        controls=np.concatenate([onset[a:b].mean(0) for a,b in blocks])
        A=np.concatenate([jac]+[j[a:b].mean(0) for a,b in blocks])
        goal=np.r_[target-y,-controls]
        weight=np.r_[np.where(off,50.,np.where(center,8.,.3)),np.full(len(controls),10.)]
        reg=[.0002,.00005,.000012,.000003][min(i,3)]
        d=fit(A,goal,weight,current[idx],reg,.16,100)
        print('norm',np.linalg.norm(d),'predicted',np.mean(abs((y+jac@d)[center])),flush=True)
        current[idx]+=.82*d
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])
if __name__=='__main__':distill(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
