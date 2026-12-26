"""Local effect of existing synapses on every action in a complete real trial."""
from aim_sequence import *
def build(out,game):
    audit=read_json(game/'audit.json')
    base=Path(audit['model'])
    assert audit['hash']==hashlib.sha256(base.read_bytes()).hexdigest()
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(base)
    names,data=logged(game,net)
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    W=Batch(net.W);wt=Batch(net.W.T.tocsr())
    save_json(out/'input.json',dict(base=str(base),game=str(game),names=names))
    np.savez(out/'stimulus.npz',**data)
    hist=[];slope=[];turn=[]
    h=net.state(len(names))
    for j in range(32):
        drive=net.drive(data['rgb'][j],visible=data['mask'][j])
        for _ in range(5):
            h[rt.ridx]=data['proxy'][j]
            hist.append(h[src[idx]])
            z=np.tanh(W@h+drive)
            slope.append(1-z*z)
            h=(1-net.alpha)*h+net.alpha*z
        turn.append((h[dst[0]]-h[dst[1]])*15/SCALE)
    y=np.stack(turn)
    for b,k in enumerate(names):
        rows=read_json(game/k/'report.json')['rows']
        assert np.max(abs(y[:,b]-np.array([r['command']*15 for r in rows[:-1]])))<.002
    np.save(out/'commands.npy',y)
    print('matched',time.strftime('%T'),flush=True)
    mat=np.lib.format.open_memmap(out/'deriv.npy',mode='w+',dtype=np.float32,shape=(32,len(names),len(idx)))
    for b in range(32):
        v=np.zeros_like(h);jac=np.zeros_like(hist[0])
        v[dst]=np.array([15,-15])[:,None]/SCALE
        for j in range(5*b+4,max(-1,5*b-31),-1):
            q=v*net.alpha*slope[j]
            jac+=q[tar[idx]]*hist[j]*raw.data[idx,None]
            v=(1-net.alpha)*v+wt@q
            v[rt.ridx]=0
        mat[b]=jac.T
        if b%4==3:print(b,time.strftime('%T'),flush=True)
    mat.flush()
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
