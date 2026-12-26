"""Compare endpoint and time-resolved supervision over the same native DNa02 inputs."""
from r49_trace import *
from r48_train import labels,score
from r44_vision import checked
from types import SimpleNamespace
from neural_guard import check
PARENT=F/'verified/sup.npz'
EDGE=Path('runs/r40/edges/edges=to-dna02.npz')
def fit(j,y,t,temporal,mask):
    # Solve a bounded local response approximation, then evaluate complete recurrent network.
    total=j.sum(0)
    x=total.copy();r=1.45*t-y.sum(0)
    if temporal:
        x=np.vstack([total,2*j.reshape(-1,len(mask))])
        r=np.r_[r,2*(1.45*t[None,:]/4-y).ravel()]
    u=np.zeros(len(mask));v=w=0.
    for step in range(1,97):
        g=(x.T@(r-x@np.expm1(u)))*np.exp(u)/len(t)-.001*u
        v=.9*v+.1*g;w=.999*w+.001*g*g
        u+=mask*.02*np.clip((v/(1-.9**step))/(np.sqrt(w/(1-.999**step))+1e-10),-1,1)
        u=np.clip(u,-.7,.7)
    return u.astype('f')
def replay(m,c):
    rgb,proxies,mask=c
    h=m.net.state(32)
    drive=m.net.drive(rgb,visible=np.tile(mask,(32,1)))
    ys=[]
    for pr in proxies:
        for _ in range(5):
            h[m.rt.ridx]=pr
            h=(1-m.net.alpha)*h+m.net.alpha*np.tanh(m.W@h+drive)
        ys.append((h[m.dst[0]]-h[m.dst[1]])*15/SCALE)
    return np.clip(ys,-15,15)
def main():
    z=[dict(np.load(G/f'current{i}.npz')) for i in range(3)]
    j=np.concatenate([a['j'] for a in z],axis=1).astype(float)
    y=np.hstack([a['turn'] for a in z]).astype(float)
    tr=records('train')
    rows=[tr[i] for i in np.load(G/'motor_ids.npy')]
    t=labels(rows)
    assert np.array_equal(t,np.r_[np.tile([1,-1],32),np.zeros(32)])
    dv=records('dev')
    m=Fast(PARENT,EDGE)
    ref=m.net.W.data.copy()
    dev=[dict(np.load(F/f'batch/dev{i}.npz')) for i in range(5)]
    def runall(frames):return np.hstack([replay(m,(a['a'],a['b'],a['mask'])) for a in frames])
    def summary(a,data):
        s=labels(data)!=0
        return dict(**score(a.sum(0),data),bias=a[:,s].mean(1).tolist(),mean_abs_bias=float(abs(a[:,s].mean(1)).mean()),
                    ratio=float(abs(a[:,s].sum(0)).sum()/abs(a[:,s]).sum()),side_std=float(a[:,s].sum(0).std()))
    base=np.hstack([np.load(G/f'sup{i}.npz')['turn'][:4] for i in range(5)])
    out={'off':dict(train=summary(y,rows),dev=summary(base,dv))}
    rng=np.random.default_rng(4903)
    p=t.copy();p[:64]*=np.repeat(rng.permutation(np.tile([1,-1],16)),2)
    full=np.ones(m.E,bool)
    arms={'endpoint':fit(j,y,t,False,full),'temporal':fit(j,y,t,True,full),'shuffle':fit(j,y,p,True,full)}
    for k,u in arms.items():
        dest=G/(k+'.npz')
        rec=checked(m,PARENT,dest,u)
        assert (m.gain()>0).all()
        v=SimpleNamespace(W=m.raw.copy());apply_checkpoint(v,dest)
        diff=np.flatnonzero(ref!=v.W.data)
        assert np.isin(diff,m.pos).all()
        m.net.W.data[m.pos]=v.W.data[m.pos]
        test=runall(z);pred=runall(dev)
        err=test-y-np.einsum('tne,e->tn',j,np.expm1(u))
        rec.update(train=summary(test,rows),dev=summary(pred,dv),relative_error=float(np.linalg.norm(err)/np.linalg.norm(test-y)))
        np.savez(G/(k+'_signals.npz'),train=test,dev=pred,u=u)
        out[k]=rec
        save(G/'progress.json',out)
        print(k,rec['dev']['direction'],rec['dev']['effective'],rec['dev']['wrong'],rec['relative_error'],flush=True)
    save(G/'done.json',out)
if __name__=='__main__':main()
