"""Offline constrained replay: preserve passing commands, correct sustained drift at fixation."""
from aim_sequence import *
from scipy.linalg import cho_factor,cho_solve

def labels(x,y,passed,active):
    n=len(passed)
    goal=y.astype(float).copy()
    weight=np.full_like(goal,1.)
    residual=y.cumsum(0)+x-x[0]
    for k in range(n):
        if not active[k]:
            weight[:,k]=.2
            continue
        if passed[k]:
            continue
        a=x[:,k]
        runs=np.split(np.arange(len(a)),np.flatnonzero(abs(np.diff(a))>.01)+1)
        holds=[b for b in runs if len(b)>=3 and b[0]<24 and abs(a[b[0]])<=1.96]
        if holds:
            ids=max(holds,key=len)
            # If the view is already within tolerance, learn a total drive near zero.
            m=ids[0]
            goal[ids,k]-=np.clip(residual[ids[-1],k],-.75,.75)/len(ids)
            weight[ids,k]=.9
            weight[ids[-1]+1:,k]=.008
        else:
            ids=max((b for b in runs if b[0]<24 and abs(a[b[0]])>1.96),key=lambda b:-abs(a[b[0]]))
            end=ids[ids<24]
            m=ids[0]
            diff=np.sign(a[m])*1.05-residual[end[-1],k]
            goal[end,k]+=diff/len(end)
            weight[end,k]=1.3
            weight[end[-1]+1:,k]=.012
    return goal,weight

def run(out,root,rounds):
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
    passed=np.array([audit['cases'][k]['passed'] for k in meta['names']])
    goal,w=labels(x,initial,passed,data['active'])
    save_json(out/'config.json',dict(root=str(root),goal=goal.tolist(),weight=w.tolist()))
    # Dense row metric penalizes both individual commands and accumulated motion.
    scale=np.minimum(1,np.minimum(start-.04,7.-start)/.7).clip(.0)
    J=np.load(root/'deriv.npy')
    A=J.reshape(-1,len(idx)).astype(float)
    A*=scale
    # Average squared per-step error plus squared integrated error.
    B=np.tril(np.ones((32,32)))
    precision=np.empty((32,40,32,40),float);precision.fill(0)
    for k in range(40):
        precision[:,k,:,k]=np.linalg.inv(np.diag(w[:,k])+.45*B.T@np.diag(w[:,k])@B)
    cov=precision.reshape(1280,1280)
    K=A@A.T
    print('kernel',time.strftime('%T'),flush=True)
    W=Batch(net.W)
    log=[];y=initial; gain0=gain.copy()
    for it in range(rounds+1):
        if it==0:
            net2,_,_,_=init(Path("runs/r34-integral/brain2.npz"))
            gain=net2.W.data/raw.data; net.W.data[:]=net2.W.data
        if it>=0:
            h=net.state(40);commands=[]
            for rgb,mask,proxy in zip(data['rgb'],data['mask'],data['proxy']):
                drive=net.drive(rgb,visible=mask)
                for _ in range(5):
                    h[rt.ridx]=proxy
                    h=(1-net.alpha)*h+net.alpha*np.tanh(W@h+drive)
                commands.append((h[dst[0]]-h[dst[1]])*15/SCALE)
            y=np.stack(commands)
        delta=y-initial
        acc=np.abs(np.cumsum(delta[:,passed],axis=0))
        print(it,'pass shift',np.round(np.percentile(acc,[50,95,100]),4),'residual',
              np.round(np.sqrt(np.mean((w*(goal-y)**2)[:,~passed],axis=0)),4),time.strftime('%T'),flush=True)
        log.append(y.tolist());save_json(out/'replay.json',log)
        if it==rounds:break
        reg=.00006
        if it==0:goal=y.copy();goal[:,passed]=initial[:,passed]
        update=scale*(A.T@cho_solve(cho_factor(K+reg*cov), (goal-y).ravel()))
        change=update*min(.97,2./np.linalg.norm(update),.66/max(abs(update)))
        gain[idx]=np.clip(gain[idx]+change,np.maximum(.04,start-.7),np.minimum(7.,start+.7))
        net.W.data[:]=raw.data*gain
        print('norm',np.linalg.norm(update),'applied',np.linalg.norm(gain[idx]-start),flush=True)
        keep=gain!=1.
        save_npz(out/f'brain{it+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))


