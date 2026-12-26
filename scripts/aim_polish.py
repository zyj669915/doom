"""Per-image adjoint of the equilibrium brain state. All matrices stay in training."""
from aim_settle import *
def exact(net,rt,dst,raw,idx,tar,h):
    wt=Batch(net.W.T.tocsr())
    jac=[]
    for x in h:
        v=np.zeros_like(x)
        v[dst]=np.array([15,-15])[:,None]/SCALE
        total=np.zeros_like(v)
        # Solve the fixed point adjoint. Alpha cancels at equilibrium.
        slope=1-x*x
        for _ in range(13):
            v*=slope
            v[rt.ridx]=0
            total+=v
            v=wt@v
        jac.append((total[tar[idx]]*x[raw.indices[idx]]*raw.data[idx,None]).T)
    return np.concatenate(jac)

def run(out,base,rounds):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    data,names,x=readsets([Path('runs/r34-center-data')])
    prior=np.load('runs/r34-f/calib.npz')
    idx=prior['idx']
    anchors=np.load('runs/r34-t/jac.npy')
    small=abs(x)<1.39
    preserve=np.r_[np.flatnonzero((abs(x)>=1.18)&(abs(x)<3)),np.arange(len(x),len(anchors))]
    anchors=anchors[np.array([abs(a)>1.55 for n,a in read_json(Path('runs/r34-t/params.json'))['labels']])]
    xsmall=x[small]
    data=[{k:np.concatenate([z[k] for z in data],axis=-1 if k=='proxy' else 0) for k in data[0]}]
    data=[{k:(a[:,ids] if k=='proxy' else a[ids]) for k,a in data[0].items()} for ids in np.array_split(np.flatnonzero(small),3)]
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data;start=current.copy()
    selected,local=np.unique(src[idx],return_inverse=True)
    t=negative()
    h=None;log=[]
    save_json(out/'params.json',dict(base=str(base),labels=[p for p,m in zip(zip(names,x.tolist()),small) if m]))
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,23 if i==0 else 15)
        onset,dv,history=forward(net,rt,dst,t,np.arange(net.n))
        print('residual',i,np.round(np.percentile(abs(y),[50,90,100]),4),
              'peak',np.round(abs(onset.cumsum(0)).max(0),3),'last',np.round(onset[-1],4),flush=True)
        log.append(dict(turn=y.tolist(),controls=onset.tolist()))
        save_json(out/'iterations.json',log)
        if i==rounds:break
        if i%2==0:
            jac=exact(net,rt,dst,raw,idx,tar,h)
            print('jac',jac.shape,np.percentile(np.linalg.norm(jac,axis=1),[0,100]),time.strftime('%T'),flush=True)
            np.save(out/f'jac{i}.npy',jac)
        e=adjoint(net,rt,dst,dv)[tar[idx]]*raw.data[idx,None]
        j=exact(net,rt,dst,raw,idx,tar,[history[-1]])
        blocks=[(6,18)]
        controls=np.concatenate([onset[a:b].mean(0) for a,b in blocks])
        A=np.concatenate([jac,anchors,j])
        goal=np.r_[-y,anchors@(start[idx]-current[idx]),-controls]
        weight=np.r_[np.full(len(y),48.),np.full(len(anchors),.065),np.tile([100.],len(controls))]
        reg=[.00035,.00012,.00004,.000015][min(i,3)]
        delta=fit(A,goal,weight,current[idx],reg,.08,140)
        print('delta',np.linalg.norm(delta),'predicted',np.mean(abs(y+jac@delta)),flush=True)
        current[idx]+=delta*min(.9,6./np.linalg.norm(delta))
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))


