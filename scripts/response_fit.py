"""Batched training of the seven-presentation response. No new connections."""
from neural_static_fit import *

def run(net,rt,dst,data,record=None):
    W=Batch(net.W)
    a=net.alpha
    n=len(data['rgb'])
    h=net.state(n)
    drive=net.drive(data['rgb'],visible=data['mask'])
    mean=np.zeros_like(h)
    deriv=np.zeros(len(h),np.float32)
    turns=[]
    for proxy in data['proxy']:
        for _ in range(NEURAL_SUBSTEPS):
            h[rt.ridx]=proxy
            if record is not None: record.append(h.copy())
            mean+=h
            z=np.tanh(W@h+drive)
            deriv+=1-(z*z).mean(1)
            h=(1-a)*h+a*z
        turns.append((h[dst[0]]-h[dst[1]])/SCALE)
    return np.array(turns),mean/35,deriv/35

def sensitivity(net,rt,dst,deriv):
    # Time-averaged linearization, including recurrent paths back to DNa02.
    a=net.alpha
    v=np.zeros(net.W.shape[0],np.float32)
    effect=v.copy()
    terms=[]
    for t in range(35):
        if t%5==0: v[dst]+=np.array([15.,-15.])/SCALE
        g=a*deriv*v
        terms.append(g)
        effect+=g
        v=(1-a)*v+net.W.T@g
        v[rt.ridx]=0
    return effect,terms[::-1]

def report(y,sign):
    ok=np.where(sign==0,np.abs(y)<=2,sign*y>=2)
    return [int(ok[sign!=0].sum()),int(ok[sign==0].sum()),float(np.min((sign*y)[sign!=0])),float(np.max(abs(y[sign==0])))]

def train(out,dirs,steps,base=None):
    out.mkdir(exist_ok=False)
    base=base or Path('runs/r27-c/half.npz')
    net,rt,dst,raw=init(base)
    assert np.array_equal(raw.indices,net.W.indices) and np.array_equal(raw.indptr,net.W.indptr)
    data=[]; signs=[]
    for d in dirs:
        folder=Path('runs')/f'r33-train-{d}'
        z=load_npz(folder/'fixed.npz')
        labels=read_json(folder/'labels.json')
        take=np.arange(len(labels))
        if d=='focus':
            take=np.array([i for i,r in enumerate(labels) if (abs(r['angle'])==15 and r['dist'] in (208,212)) or (r['kind']=='blue' and abs(r['angle'])==7)])
        if d=='sides':
            take=np.array([i for i,r in enumerate(labels) if r['dist']==204 or (r['kind']=='blue' and abs(r['angle'])!=15)])
        if d=='room':
            take=np.array([i for i,r in enumerate(labels) if abs(round(r['angle'])) in [2,4,10,18,20,26]])
        data.append(dict(rgb=z['rgb'][take],mask=z['mask'][take],proxy=z['proxy'][:,:,take]))
        signs.extend([np.sign(labels[j]['angle']) if labels[j]['enemy'] else 0 for j in take])
    sign=np.array(signs)
    source=raw.indices
    target=np.repeat(np.arange(len(raw.indptr)-1,dtype=np.int32),np.diff(raw.indptr))
    history=[]
    import os
    fine='FINE' in os.environ
    polish='POLISH' in os.environ
    current=net.W.data/raw.data
    for i in range(steps+1):
        tape=[[] for z in data]
        results=[run(net,rt,dst,z,r) for z,r in zip(data,tape)]
        turn=np.concatenate([v[0] for v in results],axis=1)
        h=np.concatenate([v[1] for v in results],axis=1)
        deriv=np.mean([v[2] for v in results],axis=0)
        y=15*np.clip(turn,-1,1).sum(0)
        scores=report(y,sign)
        print(i,scores,np.round(y[:40],1),time.strftime('%T'),flush=True)
        history.append(dict(iteration=i,scores=scores,turn=turn.tolist(),yaw=y.tolist()))
        save_json(out/'learning.json',dict(history=history,dirs=dirs,base=str(base)))
        if i==steps or (scores[2]>3.2 and scores[3]<1.): break
        effect,terms=sensitivity(net,rt,dst,deriv)
        u=effect[target]*raw.data
        # Prefer paths carrying distinct signals across roles at the same camera angle.
        delta=h[:,:80].reshape(len(h),-1,20,2)
        variability=np.std(delta,axis=2).mean((1,2))
        importance=abs(u)*variability[source]
        k=90000
        idx=np.argpartition(-importance,k)[:k]
        js=[]
        for states in tape:
            partial=np.zeros((len(idx),len(states[0][0])),np.float32)
            for state,term in zip(states,terms):
                partial+=state[source[idx]]*term[target[idx],None]
            js.append(partial.T*raw.data[idx])
        jac=np.concatenate(js).astype(float)
        del tape,states,state
        # Fit the cumulative turn directly. Limit gain changes in each iteration.
        goal=sign*4.6
        goal=np.where((sign*y>4.6),y,goal)
        resid=goal-y
        weights=np.where(sign==0,2.,1.)
        if polish:
            goal=np.where(sign!=0,sign*np.maximum(3.35,sign*y),np.clip(y,-.7,.7))
            resid=goal-y
            weights=np.where(sign==0,1.8,1.)
            weights[:80].reshape(2,40)[:,36:38]=15.
        low=np.maximum(.10-current[idx],-.12)
        high=np.minimum(4.-current[idx],.12)
        reg=.000008 if fine else .00065
        if polish: reg=.00008
        if fine:
            weights=np.where(sign==0,1.7,1.)
            weights[:80].reshape(2,40)[:,18:20]=4.
            low=np.maximum(.10-current[idx],-.28)
            high=np.minimum(4.-current[idx],.28)
        np.savez(out/"tangent.npz",idx=idx,jac=jac,current=current,goal=goal,sign=sign,y=y)
        # Newton solve for the box-constrained quadratic in sample space.
        diag=np.diag(reg/weights)
        v=np.zeros(len(y))
        def dual(v):
            t=v@jac
            d=np.clip(t,low,high)
            loss=.5*v@diag@v-v@resid+(t-.5*d)@d
            return loss,diag@v-resid+jac@d,d,t
        for _ in range(90):
            val,grad,change,t=dual(v)
            if max(abs(grad))<1e-5: break
            j=jac[:,(t>low)&(t<high)]
            step=np.linalg.solve(j@j.T+diag,grad)
            rate=1.
            while rate>1e-7 and dual(v-rate*step)[0]>val-.01*rate*(grad@step):
                rate*=.5
            v-=rate*step
        change=dual(v)[2]
        print('predicted',report(y+jac@change,sign),np.linalg.norm(change),flush=True)
        current[idx]+=change*(.74 if polish else .73 if fine else .89)
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{i+1}.npz',source=source[keep],target=target[keep],original=raw.data[keep],gain=current[keep])

if __name__=='__main__':
    train(Path(sys.argv[1]),sys.argv[4:],int(sys.argv[2]),Path(sys.argv[3]))
