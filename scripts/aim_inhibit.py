"""Fit integrated turn commands on real controls via recurrent backpropagation."""
from aim_exact import *

def learn(out,base,rounds):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(base)
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    gain=net.W.data/raw.data
    t=negative();log=[]
    save_json(out/'params.json',dict(base=str(base)))
    anchors=np.load('runs/r34-t/jac.npy')[300::2]
    center=np.load('runs/r34-u/jac4.npy')
    W=Batch(net.W)
    for it in range(rounds+1):
        wt=Batch(net.W.T.tocsr())
        h=net.state(6)
        hist=[];slope=[];cmd=[]
        for j in range(18):
            drive=net.drive(t['rgb'][j],visible=t['mask'][j])
            for _ in range(5):
                h[rt.ridx]=t['proxy'][j]
                hist.append(h[src[idx]])
                z=np.tanh(W@h+drive)
                slope.append(1-z*z)
                h=(1-net.alpha)*h+net.alpha*z
            cmd.append((h[dst[0]]-h[dst[1]])*15/SCALE)
        cmd=np.array(cmd)
        total=cmd.cumsum(0);drift=total[-1]+14*cmd[-1]
        print(it,'peak',np.round(abs(total).max(0),3),'forecast',np.round(drift,3),flush=True)
        log.append(dict(controls=cmd.tolist(),forecast=drift.tolist()))
        save_json(out/'iterations.json',log)
        if it==rounds or (np.max(abs(total))<.48 and np.max(abs(drift))<.4):break
        blocks=[(0,2),(2,6),(6,13),(13,18)]
        mats=[];targets=[]
        for a,b in blocks:
            v=np.zeros_like(h)
            j=np.zeros_like(hist[0])
            for u in range(5*b-1,max(-1,5*a-35),-1):
                if u%5==4 and u>=5*a:v[dst]+=np.array([15.,-15.])[:,None]/SCALE/(b-a)
                q=net.alpha*slope[u]*v
                j+=q[tar[idx]]*hist[u]*raw.data[idx,None]
                v=(1-net.alpha)*v+wt@q
                v[rt.ridx]=0
            mats.append(j.T);targets.append(-cmd[a:b].mean(0))
        A=np.concatenate([center,anchors]+mats)
        goal=np.r_[np.zeros(len(center)+len(anchors)),np.concatenate(targets)]
        weight=np.r_[np.full(len(center),1.),np.full(len(anchors),.10),np.repeat([1.,2.,3.,12.],6)]
        d=fit(A,goal,weight,gain[idx],.00035,.15,100)
        gain[idx]+=.93*d
        net.W.data[:]=raw.data*gain
        keep=gain!=1.
        save_npz(out/f'brain{it+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':learn(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
