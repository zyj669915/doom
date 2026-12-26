"""Backpropagation through the actual initial 10 recurrent substeps."""
from aim_exact import *
def start(out,base,rounds):
    model=init(base)
    net,rt,dst,raw=model
    out.mkdir(exist_ok=False)
    data=clips(Path('runs/r34-teacher'))
    idx=np.load('runs/r34-f/calib.npz')['idx']
    center=np.load('runs/r34-l/jac4.npy')
    anchor=np.load('runs/r34-k/jac.npy')[308::2]
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    gain=net.W.data/raw.data
    W=Batch(net.W);wt=Batch(net.W.T.tocsr())
    signs=np.sign(data['error'][0]);active=data['active']
    save_json(out/'params.json',dict(base=str(base)))
    log=[]
    for it in range(rounds+1):
        history=[];slope=[];turn=[]
        h=net.state(len(active))
        for j in range(2):
            drive=net.drive(data['rgb'][j],visible=data['mask'][j])
            for _ in range(5):
                h[rt.ridx]=data['proxy'][j]
                history.append(h[src[idx]])
                z=np.tanh(W@h+drive)
                slope.append(1-z*z)
                h=(1-net.alpha)*h+net.alpha*z
            turn.append((h[dst[0]]-h[dst[1]])*15/SCALE)
        y=np.mean(turn,axis=0)
        print(it,'worst',np.min((signs*y)[active]),'spider',turn[0][32],turn[1][32],'neg',np.round(y[~active],2),flush=True)
        log.append(np.stack(turn).tolist());save_json(out/'start.json',log)
        if it==rounds:break
        v=np.zeros_like(h)
        j=np.zeros_like(history[0])
        for t in range(9,-1,-1):
            if t in (4,9): v[dst]+=np.array([7.5,-7.5])[:,None]/SCALE
            q=v*net.alpha*slope[t]
            j+=q[tar[idx]]*history[t]*raw.data[idx,None]
            v=(1-net.alpha)*v+wt@q
            v[rt.ridx]=0
        A=np.concatenate([j.T,center,anchor])
        target=np.where(active,signs*np.clip(signs*y,.54,1.8),0)
        b=np.r_[target-y,np.zeros(len(center)+len(anchor))]
        w=np.r_[np.where(active,np.where(signs*y<.54,2.,.08),7.),np.full(len(center),1.),np.full(len(anchor),.3)]
        d=fit(A,b,w,gain[idx],.00032,.12,100)
        gain[idx]+=.85*d
        net.W.data[:]=gain*raw.data
        wt=Batch(net.W.T.tocsr())
        keep=gain!=1.
        save_npz(out/f'brain{it+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':start(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
