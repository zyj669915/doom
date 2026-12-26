"""Learn from actual failed trajectories; no saved trajectory enters live inference."""
from aim_exact import *

def replay(out,base,policy,rounds):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    t=clips(policy)
    spec=read_json(policy/'trials.json')
    audit=read_json(Path(spec['dirs'][0])/'audit.json')
    assert audit['hash']==__import__('hashlib').sha256(base.read_bytes()).hexdigest()
    fail=np.array([not audit['cases'][n]['passed'] for n in spec['names']])
    valid=t['active']
    angle=t['error']
    sign=np.sign(angle)
    save_json(out/'params.json',dict(base=str(base),policy=str(policy),names=spec['names']))
    log=[]
    A=None
    # Include frames at both ends of an action, and stationary repeats.
    use=[]
    for k in range(len(valid)):
        ids=list(range(0,32,2 if fail[k] else 4))+[31]
        for j in ids:
            if abs(angle[j,k])<=17 or not valid[k]:
                use.append((j,k))
    u,v=np.array(sorted(use)).T
    for it in range(rounds+1):
        h=net.state(len(valid));W=Batch(net.W)
        states=[];pred=[]
        for j,(rgb,mask,proxy) in enumerate(zip(t['rgb'],t['mask'],t['proxy'])):
            drive=net.drive(rgb,visible=mask)
            for i in range(5):
                h[rt.ridx]=proxy
                h=(1-net.alpha)*h+net.alpha*np.tanh(W@h+drive)
            pred.append((h[dst[0]]-h[dst[1]])*15/SCALE)
            if it==0:
                h[rt.ridx]=proxy
                states.append(h[:,v[u==j]].copy())
        y=np.array(pred)
        log.append(y.tolist())
        save_json(out/'turns.json',log)
        if it==0:
            for k,n in enumerate(spec['names']):
                rows=read_json(Path(spec['dirs'][0])/n/'report.json')['rows']
                err=np.max(abs(y[:,k].clip(-15,15)-np.array([a['command']*15 for a in rows[:-1]])))
                if err>.002:print('replay mismatch',n,err,flush=True)
                assert err<.02
        r=sign*y
        approach=(abs(angle)>2)&(abs(angle)<17)&valid
        center=(abs(angle)<1.55)&valid
        print(it,time.strftime('%T'),'wrong',sum((r[approach]<0)),'slow',sum(r[approach]<.4),
              'center',np.round(np.percentile(abs(y[center]),[50,90,100]),3),
              'drift',np.round(abs(y[:,~valid].cumsum(0)).max(0),3),flush=True)
        if it==rounds:break
        if A is None:
            seq=np.concatenate(states,axis=1)
            del states
            A=exact(net,rt,dst,raw,idx,tar,np.array_split(seq,(len(u)+55)//56,axis=1))
            del seq
            np.savez(out/'local.npz',jac=A,u=u,v=v)
            print('jac',A.shape,time.strftime('%T'),flush=True)
        error=angle[u,v];conf=abs(error)
        mag=r[u,v]
        minimum=np.minimum(1.27,np.maximum(0.,(conf-1.22)*.45))
        minimum[u==0]*=.28
        maximum=np.minimum(2.35,np.maximum(.08,(conf-1.)*.8))
        goal=np.sign(error)*np.clip(mag,minimum,maximum)
        goal[(conf<=1.55)|~valid[v]]=0
        weight=np.where(fail[v],1.,.26)*np.where(mag<minimum,1.,.12)
        weight[conf<=1.55]=5.
        weight[~valid[v]]=50.
        weight[(u<=1)&(mag<0)&valid[v]]=4
        weight[conf>16]*=.15
        delta=fit(A,goal-y[u,v],weight,current[idx],.00048,.11,135)
        factor=min(.76,17/np.linalg.norm(delta))
        print('norm',np.linalg.norm(delta),'step',factor,flush=True)
        current[idx]+=delta*factor
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{it+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])

if __name__=='__main__':replay(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
