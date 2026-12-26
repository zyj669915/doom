"""Paired static pilot. Reward modulation is a training-only model assumption."""
from r46_probe import *
from r44_vision import checked
from r41_dan import feedback
def cached(k):
    z=np.load(F/(k+'.npz'))
    return z['a'],z['b'],z['mask']
def mix(c,d,ids):
    assert np.array_equal(c[2],d[2])
    return np.concatenate([c[0],d[0][:,ids]],1),np.concatenate([c[1],d[1][:,:,ids]],2),c[2]
def fit(y,J,target,n):
    # Include pair separation and common shift through absolute endpoint losses.
    a=J[:2*n:2]-J[1:2*n:2]
    j=np.vstack([J,a]).astype(float)
    r=np.r_[target-y,(target-y)[:2*n:2]-(target-y)[1:2*n:2]]
    u=np.zeros(len(J.T));v=w=0.
    for i in range(1,97):
        grad=j.T@(r-j@np.expm1(u))*np.exp(u)
        v=.9*v+.1*grad;w=.999*w+.001*grad**2
        u+=.03*np.clip((v/(1-.9**i))/(np.sqrt(w/(1-.999**i))+1e-10),-1,1)
        u=np.clip(u,-1.4,1.25)
    return u.astype('f')
def main():
    verify()
    assert json.loads((F/'screen.json').read_text())['gate']
    assert all(x['measured']>0 for x in json.loads((F/'perturb.json').read_text()).values())
    sel=np.load(F/'candidate.npz')['indices']
    rng=np.random.default_rng(46)
    pool=np.setdiff1d(np.arange(85000),sel)
    rand=rng.choice(pool,len(sel),replace=False)
    idx=np.r_[sel,rand];k=len(sel)
    e=np.load(F/'edges.npz')
    np.savez(F/'train_edges.npz',**{q:e[q][idx] for q in e.files})
    m=Fast(BASE,F/'train_edges.npz')
    _,(tr,dv)=data(P)
    c=cached('pairs');n=c[0].shape[1]//2
    limit=min(12,16-n)
    stop=np.r_[np.flatnonzero(tr['cls']=='center')[:limit],np.flatnonzero(tr['cls']=='empty')[:limit]]
    assert limit>0
    tc=mix(c,cached('train'),stop);dc=cached('dev')
    target=np.r_[np.tile([1.,-1.],n),np.zeros(len(stop))]
    ids=np.arange(len(target))
    y,j,_=m.calc(tc,ids);J=j.T*m.g0
    zeros=np.zeros(k,'f')
    u=fit(y,J[:,:k],1.45*target,n)
    shuffled=target.copy();shuffled[:2*n]*=np.repeat(rng.choice([-1,1],n),2)
    arms=dict(frozen=np.zeros(2*k,'f'),sup=np.r_[u,zeros],
              perm=np.r_[fit(y,J[:,:k],1.45*shuffled,n),zeros],
              random=np.r_[zeros,fit(y,J[:,k:],1.45*target,n)])
    def setu(x):
        m.u=x.copy();m.apply()
    setu(arms['sup'])
    ys,js,_=m.calc(tc,ids)
    h=m.last.copy()
    pi=policy(ys)
    # PAM01 and PPL101 responses to the signed reward, with matched counterfactual.
    class View:pass
    view=View();view.net=m.net;view.E=len(mapping);view.tar=np.array([row['target'] for row in mapping])
    pos=np.array([r['positive'] for r in mapping])
    mods=[]
    for r in [1.,-.5,-1.]:
        z=feedback(view,h,np.full(len(ids),r),mapping)
        mods.append(z[pos].mean(0)-z[~pos].mean(0))
    assert np.array_equal(h,m.last)
    a=(rng.random((128,len(ids),1))>pi.cumsum(1)[None]).sum(2).clip(0,2)
    rw=reward_of(a,target[None]+1)
    factor=(SLOPES[a]-pi@SLOPES)/TEMP
    log=dict(stop=stop.tolist(),seed=46,models={})
    np.savez(F/'draws.npz',actions=a,reward=rw,mods=mods,shuffle_target=shuffled)
    def signal(r):
        return sum(z*((r==v)*factor).mean(0) for z,v in zip(mods,[1.,-.5,-1.]))
    for name,delta in [('continue',(target-pi@SLOPES)/TEMP),('dan',signal(rw)),('unpaired',signal(rng.permuted(rw,axis=0)))]:
        g=(js[:k]*m.gain()[:k,None])@delta
        du=np.clip(.06*g/rms(g),-.2,.2)
        arms[name]=np.r_[u+du,zeros].astype('f')
    for name,x in arms.items():
        rec=checked(m,BASE,F/(name+'.npz'),x)
        assert np.all((m.gain()>=.04)&(m.gain()<=6.))
        pred=y if name=='frozen' else ys if name=='sup' else m.calc(tc,ids,jac=False)[0]
        dev=run(m,dc)[0]
        if name=='frozen':np.testing.assert_allclose(dev,np.load('runs/r45/dev_static.npy'),atol=1e-5)
        a=pred[:2*n].reshape(n,2)
        rec.update(dev=metrics(dev,dv),train_gap=float(np.mean(a[:,0]-a[:,1])),train_order=int(sum(a[:,0]>a[:,1])),
                   train_both=int(sum((a[:,0]>=.8)&(a[:,1]<=-.8))),train_false=int(sum(abs(pred[2*n:])>=.8)))
        log['models'][name]=rec
        np.savez(F/(name+'_out.npz'),train=pred,dev=dev)
        save(F/'progress.json',log)
        print(name,rec['train_gap'],rec['dev']['effective'],flush=True)
    save(F/'done.json',log)
if __name__=='__main__':main()
