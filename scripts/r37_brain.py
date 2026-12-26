"""First-stage static assay only. Existing connectome edges, untrained initial network."""
from r37_data import ROOT,read,dump,gather,select
from neural_static_fit import *
from aim_grad import adjoint
import collections,time
def setup():
    set_num_threads(5)
    net=ColourConnectome()
    raw=net.W.copy()
    rt=StaticTurnRuntime(net,SCALE)
    dst=groups(net,rt)['DNa02']
    rt.W=Batch(rt.W)
    return net,rt,dst,raw
def load_rgb(rows,radius):
    xs=np.empty((len(rows),1771,3),np.float32)
    for p in sorted(set(r['source'] for r in rows)):
        z=np.load(ROOT/'cache'/(p+'.npz'))['rgb']
        for k,r in enumerate(rows):
            if r['source']==p:xs[k]=z[r['index'],[0,2,4,6].index(radius)]
    assert np.isfinite(xs).all() and xs.min()>=-1e-5 and xs.max()<=1.00001
    return xs.clip(0,1)
def blocks(n):
    return np.array_split(np.arange(n),(n+39)//40)
def visual(rt,rgb,mask):
    g=np.repeat(rt.grey,len(rgb),axis=1)
    blank=rt.grey.copy()
    lum=contrast_input(rgb,mask)
    out=[]
    for _ in range(4):
        g=rt._advance(g,lum)
        blank=rt._advance(blank,np.full_like(lum[:1],.5))
        out.append(np.clip((np.maximum(g[rt.gidx],0)-np.maximum(blank[rt.gidx],0))*rt.scale,-1,1))
    return np.stack(out)
def run(model,rgb,mask,proxy,idx=None,tar=None):
    net,rt,dst,raw=model
    W=Batch(net.W)
    history=[];slopes=[];turn=[]
    h=net.state(len(rgb));drive=net.drive(rgb,visible=mask)
    for pr in proxy:
        for j in range(5):
            h[rt.ridx]=pr
            if idx is not None:history.append(h[raw.indices[idx]])
            z=np.tanh(W@h+drive)
            if idx is not None:slopes.append(1-z*z)
            h=(1-net.alpha)*h+net.alpha*z
        turn.append((h[dst[0]]-h[dst[1]])*15/SCALE)
    act=np.stack(turn)
    if idx is None:return act,h
    assert np.max(abs(act))<15
    # derivative of cumulative DNa02 over 4 actual steps from reset
    wt=Batch(net.W.T.tocsr());v=np.zeros_like(h);jac=np.zeros_like(history[0])
    for j in range(19,-1,-1):
        if j%5==4:v[dst]+=np.array([15,-15])[:,None]/SCALE
        q=net.alpha*slopes[j]*v
        jac+=q[tar[idx]]*history[j]*raw.data[idx,None]
        v=(1-net.alpha)*v+wt@q;v[rt.ridx]=0
    return act,jac.T

DEV={4,11,17,18,19,20}
def prepare(out,train,dev,radius):
    out.mkdir(exist_ok=False,parents=True)
    assert len(train)>=18 and len(dev)>0
    assert not set(r['hash'] for r in train)&set(r['hash'] for r in dev)
    assert all(1<=r['map']<=16 and r['map'] not in DEV for r in train) and all(r['map'] in DEV for r in dev)
    print('samples',len(train),len(dev),radius,flush=True)
    dump(out/'split.json',dict(train=train,dev=dev,radius=radius))
    model=setup();net,rt,dst,raw=model
    mask=np.load(ROOT/'mask.npy')
    for name,rows in [('train',train),('dev',dev)]:
        rgb=load_rgb(rows,radius);vis=np.tile(mask,(len(rgb),1))
        proxies=[]
        for ids in blocks(len(rows)):
            proxies.append(visual(rt,rgb[ids],vis[ids]))
            print(name,'eyes',ids[-1],time.strftime('%T'),flush=True)
        proxy=np.concatenate(proxies,axis=2)
        np.savez(out/(name+'.npz'),rgb=rgb,mask=vis,proxy=proxy)
        if name=='dev':break
        # choose edges from training stimuli only, before reading the task labels
        ids=np.random.default_rng(371).permutation(len(rows))[:40]
        _,h=run(model,rgb[ids],vis[ids],proxy[:,:,ids])
        e=adjoint(net,rt,dst,np.ones(net.n,np.float32)).sum(1)
        tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
        strength=abs(e[tar]*raw.data)*np.std(h,axis=1)[raw.indices]
        idx=np.argpartition(-strength,85000)[:85000]
        turns=[];grads=[]
        for ids in blocks(len(train)):
            a,g=run(model,rgb[ids],vis[ids],proxy[:,:,ids],idx,tar)
            turns.append(a);grads.append(g)
            print('jac',ids[-1],time.strftime('%T'),flush=True)
        t=np.concatenate(turns,axis=1)
        print('initial',np.percentile(t.sum(0),[0,25,50,75,100]),flush=True)
        np.savez(out/'sensitivity.npz',source=raw.indices[idx],target=tar[idx],original=raw.data[idx],idx=idx,
                 turns=t,jac=np.concatenate(grads))
def split(routes,spacing=18):
    rows=gather(range(routes))
    return select([r for r in rows if r['map'] not in DEV],1,16,72,spacing),select([r for r in rows if r['map'] in DEV],1,20,48,spacing)
if __name__=='__main__':
    prepare(Path(sys.argv[1]),*split(int(sys.argv[2])),int(sys.argv[3]))

