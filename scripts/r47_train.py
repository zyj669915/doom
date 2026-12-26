"""Static paired losses and pathway ablations, same parent and samples as R46."""
from r47_setup import *
from static_enemy import save_npz
from types import SimpleNamespace
T=np.r_[np.tile([1.,-1.],10),np.zeros(12)]
def fit47(y,J,rev,sym):
    y=y.astype(float);J=J.astype(float)
    u=np.zeros(J.shape[1]);v=w=0.
    for i in range(1,97):
        p=y+J@np.expm1(u)
        residual=1.45*T-p
        pairs=residual[:20].reshape(10,2)
        delta=pairs[:,0]-pairs[:,1]
        pairs+=delta[:,None]*[1,-1]
        pairs-=sym*p[:20].reshape(10,2).sum(1,keepdims=True)
        residual-=rev*T*np.minimum(T*p,0)
        grad=(J.T@residual)*np.exp(u)
        v=.9*v+.1*grad;w=.999*w+.001*grad**2
        u+=.03*np.clip((v/(1-.9**i))/(np.sqrt(w/(1-.999**i))+1e-10),-1,1)
        u=np.clip(u,-1.4,1.25)
    return u.astype('f')
def score(y,t):
    side=t!=0;a=action(y)
    return [int(sum(b)) for b in [side&(y*t>0),side&(a==t),side&(a==-t),side&(a==0),(t==1)&(a==1),(t==-1)&(a==-1),a==t]]
def main():
    verify()
    z=np.load(G/'init.npz')
    y,J,d=z['y'],z['J'],z['down']
    tc,dc=inputs()
    _,(_,dv)=data(P)
    t=dv['action'].astype(int)-1
    m=Fast(BASE,G/'edges.npz')
    sel=np.load(F/'candidate.npz')['indices']
    parent=dict(np.load(BASE))
    assert np.array_equal(parent['target'][sel],m.tar) and np.array_equal(parent['source'][sel],m.src)
    f=G/'verified';f.mkdir(exist_ok=True)
    out={}
    def evaluate(tag,u,train,dev,n):
        a=train[:20].reshape(10,2)
        rec=dict(train=score(train,T),dev=score(dev,t),changed=n,metrics=metrics(dev,dv),
                 both=int(sum((a[:,0]>=.8)&(a[:,1]<=-.8))),asym=float(abs(a.sum(1)).mean()))
        out[tag]=rec
        np.savez(G/(tag+'_out.npz'),train=train,dev=dev,u=u)
        save(G/'progress.json',out)
        print(tag,rec['dev'],rec['both'],rec['asym'],flush=True)
    arms={}
    for tag,r,s in [('sup',0,0),('both',6,2),('reverse',6,0),('sym',0,2)]:
        arms[tag]=fit47(y,J,r,s)
    old=fit(y,J,1.45*T,10)
    np.testing.assert_allclose(arms['sup'],old,atol=2e-4)
    arms['sup']=old
    for tag,r,s in [('sup',0,0),('both',6,2)]:
        for name,mask in [('up',~d),('down',d)]:
            u=np.zeros(256,'f');u[mask]=fit47(y,J[:,mask],r,s)
            arms[tag+'_'+name]=u
            arms[tag+'_keep_'+name]=arms[tag]*mask
    frozen=np.load(F/'frozen_out.npz')
    evaluate('frozen',np.zeros(256),frozen['train'],frozen['dev'],0)
    for tag,u in arms.items():
        gain=parent['gain'].copy()
        gain[sel[u!=0]]=m.g0[u!=0]*np.exp(u[u!=0])
        assert np.all((gain>=.04)&(gain<=6))
        path=f/(tag+'.npz')
        save_npz(path,**{**parent,'gain':gain})
        check(path)
        v=SimpleNamespace(W=m.raw.copy());apply_checkpoint(v,path)
        assert np.array_equal(v.W.indices,m.raw.indices) and np.array_equal(v.W.indptr,m.raw.indptr)
        assert (v.W.data*m.raw.data>0).all()
        m.net.W.data[m.pos]=v.W.data[m.pos]
        m.WT.W.data[m.tp]=v.W.data[m.pos]
        # Non-selected parent entries must also be identical in the reloaded graph.
        np.testing.assert_array_equal(v.W.data,m.net.W.data)
        train=m.calc(tc,np.arange(32),jac=False)[0]
        dev=run(m,dc)[0]
        if tag=='sup':
            for k,a in [('train',train),('dev',dev)]:
                np.testing.assert_allclose(a,np.load(F/'sup_out.npz')[k],atol=1e-5)
        evaluate(tag,u,train,dev,int(sum(gain!=parent['gain'])))
    save(G/'done.json',out)
if __name__=='__main__':main()
