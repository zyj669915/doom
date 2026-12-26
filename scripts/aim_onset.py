"""Fit early turns and cumulative negative drift, anchoring learned approach responses."""
from aim_settle import *

def run(out,base,rounds):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(base)
    root=Path('runs/r34-f')
    z=np.load(root/'calib.npz')
    idx=z['idx'];jac=z['jac'];y=z['y'].astype(float)
    labels=read_json(root/'config.json')['labels']
    x=np.array([a for n,a in labels])
    neg=np.array([n not in ROSTER.values() for n,a in labels])
    center=(abs(x)<1.18)&~neg
    flank=(abs(x)>2)&~neg
    src=raw.indices
    tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    gain=net.W.data/raw.data
    assert np.max(abs(gain-z['initial']))<1e-4
    selected,local=np.unique(src[idx],return_inverse=True)
    data=clips(Path('runs/r34-teacher'))
    signs=np.sign(data['error'][0,:34])
    assert data['active'][:34].all()
    early={k:(a[:4,:,:34] if k=='proxy' else a[:4,:34]) for k,a in data.items() if k in ('proxy','rgb','mask')}
    ctrl=negative()
    save_json(out/'params.json',dict(base=str(base),anchor=str(root)))
    logs=[]
    for i in range(rounds+1):
        blocks=[];goals=[];weights=[]
        for onset,t in [(True,early),(False,ctrl)]:
            v,d,h=forward(net,rt,dst,t,selected)
            if onset:
                starts=v*signs
                print('start',np.round(np.percentile(starts,[0,50,100],axis=1),2),flush=True)
            else:
                controls=v
                print(i,'peak',np.round(abs(v.cumsum(0)).max(0),3),'end',np.round(v[-1],4),flush=True)
            if i==rounds:continue
            e=adjoint(net,rt,dst,d)[tar[idx]]*raw.data[idx,None]
            j=response_jac(np.stack(h),local,e).T.reshape(*v.shape,-1)
            if onset and i==0:
                for a,b,floor in [(0,2,.22),(2,4,1.35)]:
                    avg=starts[a:b].mean(0)
                    blocks.append(j[a:b].mean(0))
                    goals.append(signs*(avg.clip(floor,2.3)-avg))
                    weights.append(np.where(avg<floor,2.,.1))
            if not onset:
                for a,b in [(0,1),(1,2),(2,4),(4,7),(7,12),(12,18)]:
                    blocks.append(j[a:b].mean(0))
                    goals.append(-v[a:b].mean(0))
                    weights.append(np.full(6,60.))
        logs.append(dict(start=starts.tolist(),control=controls.tolist()))
        save_json(out/'metrics.json',logs)
        if i==rounds:break
        r=np.sign(x)*y
        minimum=np.minimum(1.13,np.maximum(0.,(abs(x)-1.2)*.31))
        goal=np.sign(x)*np.clip(r,minimum,2.2)
        goal[neg|center]=0
        w=np.where(center,10.,np.where(neg,0.01,np.where(r<minimum,1.4,.18)))
        if i>0:
            w[:]=.3
            goal=y.copy()
        A=np.ascontiguousarray(np.concatenate([jac]+blocks),dtype=np.float32)
        delta=fit(A,np.concatenate([goal-y]+goals),np.concatenate([w]+weights),gain[idx],.00018 if i==0 else .00004,.18 if i==0 else .05,80)
        gain[idx]+=delta*.92
        y+=jac@delta*.92
        net.W.data[:]=raw.data*gain
        keep=gain!=1
        print('update',np.linalg.norm(delta),flush=True)
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
