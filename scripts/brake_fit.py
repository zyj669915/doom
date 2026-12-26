"""Train internal synapses to suppress residual DNa02 drift and preserve approach turns."""
from aim_grad import *
from scipy.linalg import cholesky

def fit(A,b,weight,initial,reg,limit,passes=80):
    lo=np.maximum(.04-initial,-limit)
    hi=np.minimum(6.-initial,limit)
    D=np.diag(reg/weight)
    aa=A.astype(float)
    L=cholesky(aa@aa.T+D,lower=True)
    del aa
    inv=solve_triangular(L,np.eye(len(b)),lower=True)
    P=inv.astype(np.float32)@A
    r=inv@b
    R=inv@D@inv.T
    def fun(u):
        v=u.astype(np.float32)@P
        d=np.clip(v,lo,hi)
        return .5*u@R@u-u@r+float(np.dot(v-.5*d,d)),R@u-r+P@d
    opt=minimize(fun,np.zeros_like(r),jac=True,method='L-BFGS-B',options=dict(maxiter=passes,ftol=1e-10,maxcor=15))
    delta=np.clip((inv.T@opt.x)@A,lo,hi)
    return delta

def readsets(sets):
    data=[];names=[];angles=[]
    for root in sets:
        labels=read_json(root/'labels.json')
        for p in sorted(root.glob('*.npz'),key=lambda p:int(p.stem)):
            start=int(p.stem)
            z=dict(np.load(p))
            choose=np.arange(len(z['rgb']))
            if root.name=='r34-rest' and len(sets)>1:
                choose=np.array([i for i in choose if abs(labels[start+i][1]) in [0,1,15]])
            data.append(dict(rgb=z['rgb'][choose],mask=z['mask'][choose],proxy=z['proxy'][:,choose]))
            for i in choose:
                name,a=labels[start+i]; names.append(name);angles.append(a)
    return data,names,np.array(angles)

def steady(model,data,old,iterations=24):
    net,rt,dst,raw=model
    W=Batch(net.W)
    turns=[];d=[];states=[]
    for i,z in enumerate(data):
        drive=net.drive(z['rgb'],visible=z['mask'])
        h=net.state(len(z['rgb'])) if old is None else old[i]
        for j in range(iterations):
            h[rt.ridx]=z['proxy']
            y=np.tanh(W@h+drive)
            h=(1-net.alpha)*h+net.alpha*y
        h[rt.ridx]=z['proxy']
        d.append(1-(y*y).mean(1))
        states.append(h)
        turns.append((h[dst[0]]-h[dst[1]])*15/SCALE)
    return np.concatenate(turns),states,np.mean(d,axis=0)

def train(out,base,roots,rounds):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    assert np.array_equal(net.W.indices,raw.indices)
    data,names,x=readsets(roots)
    neg=np.array([n not in ROSTER.values() for n in names])
    goal=np.where(neg,0.,.21*np.sign(x)*np.clip(abs(x)-1.16,0,1.25))
    weights=np.where(neg,30.,np.where(abs(x)<1.19,6.,.5))
    labels=list(zip(names,x.tolist()))
    save_json(out/'config.json',dict(base=str(base),labels=labels,goal=goal.tolist()))
    src=raw.indices
    tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    h=None;log=[]
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,25 if i==0 else 16)
        center=np.abs(y[(abs(x)<1.2)&~neg])
        print(i,len(y),time.strftime('%T'),np.round(np.percentile(center,[50,90,100]),4),np.round(y[neg],4),flush=True)
        log.append(y.tolist());save_json(out/'training.json',log)
        if i==rounds:break
        e=adjoint(net,rt,dst,deriv).sum(1)
        # Select projection paths from the graph, not by object category.
        v=np.mean([np.std(a,axis=1) for a in h],axis=0)
        importance=np.abs(e[tar]*raw.data)*v[src]
        idx=np.argpartition(-importance,85000)[:85000]
        jac=np.concatenate([a[src[idx]].T for a in h])*(e[tar[idx]]*raw.data[idx])
        jac=np.ascontiguousarray(jac,dtype=np.float32)
        reg=[.00025,.00005,.00001,.000002][min(i,3)]
        d=fit(jac,goal-y,weights,current[idx],reg,.18 if i<2 else .11)
        print('pred error',np.mean((y+jac@d-goal)**2)**.5,'norm',np.linalg.norm(d),flush=True)
        current[idx]+=.9*d
        net.W.data[:]=raw.data*current
        keep=current!=1
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])

if __name__=='__main__':
    train(Path(sys.argv[1]),Path(sys.argv[2]),list(map(Path,sys.argv[4:])),int(sys.argv[3]))
