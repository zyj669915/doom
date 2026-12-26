"""Fit cumulative DNa02 output on observed trajectories using a constrained least-squares step."""
from aim_sequence import *
from scipy.linalg import cho_factor,cho_solve

def targets(x,y,audit,names):
    s=y.astype(float).cumsum(0)+x-x[0]
    goal=np.zeros_like(s)
    var=np.full_like(s,.0001)
    # Low variance keeps previous movement at a stable solution.
    var[abs(s)>=.8]=.00000015
    var[abs(s)<.8]=np.clip((.8-abs(s[abs(s)<.8]))**2*.035,.000002,.04)
    changed=np.zeros_like(s,dtype=bool)
    for k,name in enumerate(names):
        score=audit['cases'][name]
        if 'drift' in score:
            var[:,k]=.015
            continue
        if score['passed']:continue
        a=x[:,k]
        groups=np.split(np.arange(32),np.flatnonzero(abs(np.diff(a))>.01)+1)
        # Keep the last stable view within tolerance; train earlier arrival for slow trials.
        if score['first'] is None and 2 < abs(a[-1]) < 2.15 and len(groups[-1])>=9:
            # Learn a slightly larger final approach when the last image is near tolerance.
            t=groups[-1][0]-1
            assert 0<=t<24
            ids=np.array([t])
            change=np.sign(a[-1])*(abs(a[-1])-1.94)
        elif (score['first'] or 99)>24:
            ids=max([g for g in groups if g[0]<24],key=lambda g:-abs(a[g[0]]))
            ids=ids[ids<=23]
            change=np.sign(a[ids[0]])*.91-s[ids[-1],k]
        else:
            options=[g for g in groups if len(g)>=3 and abs(a[g[0]])<2 and g[0]<=26]
            if not options:continue
            ids=options[-1]
            change=-np.sign(s[ids[-1],k])*max(abs(s[ids[-1],k])-.46,.08)
        start=ids[0];end=ids[-1]
        var[start:,k]=.1
        var[ids,k]=.004
        goal[ids,k]=change*np.linspace(1/len(ids),1,len(ids))
        var[end,k]=.0004
        changed[ids,k]=True
        print(name,start,end,round(change,3))
    return goal,var,changed

def train(out,root,rounds):
    out.mkdir(exist_ok=False)
    meta=read_json(root/'input.json')
    base=Path(meta['base'])
    audit=read_json(Path(meta['game'])/'audit.json')
    net,rt,dst,raw=init(base)
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    gain=net.W.data/raw.data;start=gain[idx].copy()
    data=dict(np.load(root/'stimulus.npz'))
    x=data['error'];initial=np.load(root/'commands.npy')
    goal,var,changed=targets(x,initial,audit,meta['names'])
    save_json(out/'config.json',dict(root=str(root),goal=goal.tolist(),variance=var.tolist()))
    scale=np.minimum(1,np.minimum(start-.04,7.-start)/.8).clip(.0)
    A=np.load(root/'deriv.npy').cumsum(axis=0,dtype=float).reshape(-1,len(idx))
    A*=scale
    K=A@A.T
    W=Batch(net.W)
    log=[];y=initial
    last=np.where(changed,np.arange(32)[:,None],-1).max(0)
    b=np.flatnonzero(last>=0)
    for i in range(rounds+1):
        if i:
            h=net.state(40);commands=[]
            for rgb,mask,proxy in zip(data['rgb'],data['mask'],data['proxy']):
                drive=net.drive(rgb,visible=mask)
                for _ in range(5):
                    h[rt.ridx]=proxy
                    h=(1-net.alpha)*h+net.alpha*np.tanh(W@h+drive)
                commands.append((h[dst[0]]-h[dst[1]])*15/SCALE)
            y=np.stack(commands)
        resid=goal-(y-initial).cumsum(0)
        acc=np.abs(resid[var<.000001])
        print(i,'turn change',np.round(np.percentile(acc,[50,95,100]),6),'miss',
              np.round(resid[last[b],b],4),time.strftime('%T'),flush=True)
        log.append(y.tolist());save_json(out/'replay.json',log)
        if i==rounds:break
        # Learn the correction, then reduce the approximation error at preserved views.
        
        s=initial.cumsum(0)+x-x[0]
        before=np.arange(32)[:,None]<np.where(changed,np.arange(32)[:,None],99).min(0)
        idxlock=(abs(s)>.995)&before
        threshold=(abs(abs(s)-.8)<.065)&before
        protect=idxlock|threshold
        final=np.zeros_like(protect)
        final[last[b],b]=True
        # Constrain integrated errors that can switch a turn. Earlier stimuli stay free within a tolerance.
        if i==0:
            wt=np.where(protect,1e-6,np.where(final,.000001,np.where(changed,.025,.07)))
        else:
            wt=np.where(protect,.000003,np.where(final,.000003,.8))
            resid[~(protect|final)]=0.
        keep=(abs(resid)>.00000001)|protect|final
        if i>0:
            actual=s+(y-initial).cumsum(0)
            overshoot=(abs(s)<.735)&(abs(actual)>.78)&before
            resid[overshoot]=np.sign(s[overshoot])*.76-actual[overshoot]
            wt[overshoot]=.00005
            keep|=overshoot
        rows=keep.ravel()
        D=K[rows][:,rows]+np.diag(wt.ravel()[rows])
        update=scale*(A[rows].T@cho_solve(cho_factor(D),resid.ravel()[rows]))

        print("lock",np.max(abs(resid[protect])),np.sum(protect),flush=True)
        delta=update*min(.99,5/max(1e-9,np.linalg.norm(update)),.65/max(1e-9,max(abs(update))))
        gain[idx]=np.clip(gain[idx]+delta,np.maximum(.04,start-.8),np.minimum(7.,start+.8))
        net.W.data[:]=raw.data*gain
        print('norm',np.linalg.norm(update),'applied',np.linalg.norm(gain[idx]-start),flush=True)
        keep=gain!=1.
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))



