"""Paired supervised perturbation of two original visual projection stages."""
from r44_action import *
from r40_edges import locate
from r40_paths import structure
from types import SimpleNamespace

def build(path):
    s=structure();t=s['types']
    def ids(*prefix):
        return np.flatnonzero(np.logical_or.reduce([np.char.startswith(t,k) for k in prefix]))
    mid=ids('AOTU019','AOTU025')
    a=locate(s['W'],mid,ids('LC10a'))
    b=locate(s['W'],s['dna'],mid)
    print(len(a[0]),len(b[0]),'connected first edges',np.isin(a[1],b[2]).sum(),flush=True)
    assert (len(a[0]),len(b[0]))==(317,4)
    np.savez(path,**dict(zip(['pos','target','source','original'],map(np.concatenate,zip(a,b)))))
    return int(np.isin(a[1],b[2]).sum())

def checked(m,p,path,u):
    m.u=u;m.apply()
    overlap,_=save_model_npz(m,p,path)
    def reload(q):
        v=SimpleNamespace(W=m.raw.copy())
        apply_checkpoint(v,q)
        assert np.array_equal(v.W.indices,m.raw.indices) and np.array_equal(v.W.indptr,m.raw.indptr)
        assert (v.W.data*m.raw.data>0).all()
        return v.W.data
    v=reload(path)
    np.testing.assert_allclose(v,m.net.W.data,atol=0,rtol=2e-6)
    diff=np.flatnonzero(v!=reload(p))
    assert np.isin(diff,m.pos[u!=0]).all()
    return dict(changed=len(diff),overlap=overlap)

def main():
    verify()
    f=D/'vision';f.mkdir(parents=True,exist_ok=True)
    p=Path('runs/r37/full4/adaptive/calibrated.npz')
    ed=f/'edges.npz'
    res=dict(parent=sha(p),linked=build(ed),models={})
    m=Fast(p,ed)
    assert len(np.unique(m.pos))==321
    _,(tr,dv)=data(P)
    tc,dc=cache('train'),cache('dev')
    y,J=run(m,tc,True)
    J=J.astype(float)*m.g0
    np.savez(f/'jac.npz',J=J,y=y)
    base=run(m,dc)[0]
    np.save(f/'frozen.npy',base)
    res['models']['frozen']=dict(train=metrics(y,tr),dev=metrics(base,dv))
    early=np.arange(321)<317
    full=np.ones(321,bool)
    dest=1.45*(tr['action'].astype(int)-1)
    masks={'joint':full,'early':early,'late':~early,**{f'shuffle{s}':full for s in seeds}}
    print('Jac peaks',abs(J[:,early]).max(),abs(J[:,~early]).max(),flush=True)
    for k,mask in masks.items():
        q=np.arange(len(y))
        if k.startswith('shuffle'):q=np.random.default_rng(int(k[7:])).permutation(q)
        u=optimize(y,J,dest[q],tr['cls'][q],mask)
        u[mask]=np.clip(u[mask],np.log(.040001/m.g0[mask]),np.log(5.99999/m.g0[mask]))
        rec=checked(m,p,f/(k+'.npz'),u)
        a,b=run(m,tc)[0],run(m,dc)[0]
        np.save(f/(k+'.npy'),b)
        np.save(f/(k+'_train.npy'),a)
        rec.update(train=metrics(a,tr),dev=metrics(b,dv),vs_off=contrast(b,base,dv),
            approx_error=rms(a-y-J@np.expm1(u)),actual=rms(a-y),train_delta=contrast(a,y,tr))
        res['models'][k]=rec
        save(f/'progress.json',res)
        print(k,rec['vs_off'],flush=True)
    save(f/'done.json',res)
if __name__=='__main__':main()
