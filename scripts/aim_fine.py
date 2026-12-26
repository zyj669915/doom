"""Correct for center errors without sacrificing the new onset and flank turns."""
from aim_settle import *

def run(out,base,rounds):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    data,names,x=readsets([Path('runs/r34-center-data')])
    prior=np.load('runs/r34-f/calib.npz')
    idx=prior['idx']; anchors=prior['jac'][len(names):]
    neg=abs(x)>3
    center=abs(x)<1.17
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    start=current.copy()
    selected,local=np.unique(src[idx],return_inverse=True)
    t=negative()
    h=None;log=[]
    save_json(out/'params.json',dict(base=str(base),labels=list(zip(names,x.tolist()))))
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,22 if i==0 else 11)
        onset,dv,history=forward(net,rt,dst,t,selected)
        print('center',i,np.round(np.percentile(abs(y[center]),[50,90,100]),4),
              'peak',np.round(abs(onset.cumsum(0)).max(0),3),'last',np.round(onset[-1],4),flush=True)
        log.append(dict(turn=y.tolist(),controls=onset.tolist()))
        save_json(out/'iterations.json',log)
        if i==rounds:break
        effect=adjoint(net,rt,dst,deriv).sum(1)
        jac=np.concatenate([a[src[idx]].T for a in h])*(effect[tar[idx]]*raw.data[idx])
        e=adjoint(net,rt,dst,dv)[tar[idx]]*raw.data[idx,None]
        j=response_jac(np.stack(history),local,e).T.reshape(18,6,-1)
        blocks=[(0,1),(1,3),(3,6),(6,12),(12,18)]
        controls=np.concatenate([onset[a:b].mean(0) for a,b in blocks])
        A=np.concatenate([jac,anchors]+[j[a:b].mean(0) for a,b in blocks])
        target=np.sign(x)*np.clip((abs(x)-1.15)*.34,0,.45)
        target[neg]=0
        goal=np.r_[target-y,anchors@(start[idx]-current[idx]),-controls]
        weight=np.r_[np.where(neg,0.01,np.where(center,30.,.75)),np.full(len(anchors),.022),np.full(len(controls),145.)]
        reg=[.00004,.000005,.000001,.00000025][min(i,3)]
        delta=fit(A,goal,weight,current[idx],reg,.28,240)
        print('delta',np.linalg.norm(delta),'predicted',np.mean(abs((y+jac@delta)[center])),flush=True)
        current[idx]+=.76*delta
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
