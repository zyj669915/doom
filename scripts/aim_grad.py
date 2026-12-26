"""Local linearization of the actual recurrent turn network over continuous clips."""
from aim_inputs import *
from scipy.optimize import minimize
from scipy.linalg import solve_triangular

@njit(parallel=True,cache=True)
def response_jac(history,src,effects):
    # One row per existing edge, one column per time and trial.
    steps=history.shape[0]//5
    n=history.shape[2]
    result=np.zeros((len(src),steps*n),np.float32)
    for k in prange(len(src)):
        j=src[k]
        for t in range(steps):
            for l in range(min(5*t+5,effects.shape[1])):
                g=effects[k,l]
                if g!=0:
                    for b in range(n):
                        result[k,t*n+b]+=g*history[5*t+4-l,j,b]
    return result

def adjoint(net,rt,dst,deriv):
    a=net.alpha
    v=np.zeros(net.n,np.float32)
    v[dst]=np.array([15,-15])/SCALE
    terms=[]
    for _ in range(30):
        g=a*deriv*v
        terms.append(g)
        v=(1-a)*v+net.W.T@g
        v[rt.ridx]=0.
    return np.stack(terms,axis=1)

def clips(path):
    names=read_json(path/'trials.json')['names']
    z=load_npz(path/'visual.npz') if (path/'visual.sha256.json').exists() else dict(np.load(path/'visual.npz'))
    z['active']=np.array([suite()[k]['kind'] in ROSTER for k in names])
    return z

def forward(net,rt,dst,data,selected=None):
    n=data['rgb'].shape[1]
    h=net.state(n);a=net.alpha
    W=Batch(net.W)
    deriv=np.zeros(net.n,np.float32)
    history=[]; turns=[]
    for t,(rgb,mask,proxy) in enumerate(zip(data['rgb'],data['mask'],data['proxy'],strict=True)):
        drive=net.drive(rgb,visible=mask)
        for _ in range(5):
            h[rt.ridx]=proxy
            if selected is not None: history.append(h[selected].copy())
            z=np.tanh(W@h+drive)
            deriv+=1-(z*z).mean(1)
            h=(1-a)*h+a*z
        turns.append((h[dst[0]]-h[dst[1]])*15/SCALE)
        if t%8==0:print(t,n,time.strftime('%T'),flush=True)
    return np.stack(turns),deriv/(len(turns)*5),history

def choose(net,rt,dst,raw,data,k):
    # Use response to input variation and original graph structure, no category labels.
    effect=adjoint(net,rt,dst,np.ones(net.n,np.float32))
    W=Batch(net.W)
    drive=net.drive(data['rgb'][0],visible=data['mask'][0])
    h=net.state(drive.shape[1])
    variability=np.zeros(net.n,np.float32)
    for t in range(22):
        h[rt.ridx]=data['proxy'][min(t//5,len(data['proxy'])-1)]
        h=(1-net.alpha)*h+net.alpha*np.tanh(W@h+drive)
        if t in [7,13,21]:variability+=np.std(h,axis=1)
    score=np.linalg.norm(effect,axis=1)
    source=raw.indices
    target=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    importance=score[target]*abs(raw.data)*variability[source]
    idx=np.argpartition(-importance,k)[:k]
    return idx,target,source

def collect(base,folders,out,k=78000):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(base)
    assert np.array_equal(net.W.indices,raw.indices) and NEURAL_SUBSTEPS==5
    data=[clips(p) for p in folders]
    idx,tar,src=choose(net,rt,dst,raw,data[0],k)
    selected,local=np.unique(src[idx],return_inverse=True)
    print('selected',len(selected),flush=True)
    save_json(out/'source.json',dict(base=str(base),folders=list(map(str,folders))))
    np.savez(out/'edges.npz',idx=idx,source=src,target=tar,original=raw.data,current=net.W.data/raw.data)
    for i,b in enumerate(data):
        turns,deriv,hist=forward(net,rt,dst,b,selected)
        print('range',turns.min(),turns.max(),time.strftime('%T'),flush=True)
        e=adjoint(net,rt,dst,deriv)[tar[idx]]*raw.data[idx,None]
        history=np.stack(hist)
        del hist
        j=response_jac(history,local,e)
        del history
        np.save(out/f'jac{i}.npy',j)
        np.savez(out/f'out{i}.npz',turns=turns,active=b['active'],angle=b['error'])
        del j
        print('ready',i,time.strftime('%T'),flush=True)

if __name__=='__main__':collect(Path(sys.argv[2]),[Path(f) for f in sys.argv[3:]],Path(sys.argv[1]))
