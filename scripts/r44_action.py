"""Offline action-conditioned plasticity. Never expose chosen actions to inference."""
from r43_train import *
D=Path('runs/r44')

def verify():
    for p,h in json.loads((R/'input.json').read_text()).items():assert sha(Path(p))==h
    cfg=json.loads((MB/'config.json').read_text())
    for k in ['train','dev']:assert sha(P/(k+'.npz'))==cfg[k]
    assert sha(ED)==cfg['edges']

def matched(g,m):
    g=g/rms(g)
    lo,hi=0.,1.
    def step(v):
        return np.clip(g*v,np.maximum(-.2,np.log(.04/m.g0)),np.minimum(.2,np.log(6/m.g0))).astype('f')
    while rms(step(hi))<.06 and hi<1e12:hi*=2
    for _ in range(48):
        mid=(lo+hi)/2
        if rms(step(mid))<.06:lo=mid
        else:hi=mid
    u=step(hi)
    assert abs(rms(u)-.06)<1e-6
    return u

def main():
    verify()
    _,(tr,dv)=data(P)
    dc=cache('dev')
    for s in seeds:
        f=D/str(s);f.mkdir(exist_ok=True,parents=True)
        if (f/'done.json').exists():continue
        p=R/f'seed{s}'/'Eoff_subset61.npz'
        trial=OUT/str(s)/'trial.npz'
        z=dict(np.load(trial));assert str(z['parent_hash'])==sha(p)
        m=Fast(p,ED)
        pi=policy(z['y'])
        rng=np.random.default_rng(s)
        a=(rng.random((128,len(pi),1))>pi.cumsum(1)[None]).sum(2).clip(0,2)
        factor=(SLOPES[a]-pi@SLOPES)/TEMP
        rew=reward_of(a,tr['action'][None,:])
        shuffled=rng.permuted(factor,axis=0)
        np.testing.assert_array_equal(np.sort(shuffled,axis=0),np.sort(factor,axis=0))
        np.savez(f/'samples.npz',actions=a,rewards=rew,factor=factor,shuffle=shuffled)
        base=np.load(OUT/str(s)/'off.npy')
        res=dict(parent=sha(p),trial=sha(trial),off=metrics(base,dv))
        for k,b in [('action',factor),('shuffle',shuffled),('plain',np.ones_like(factor))]:
            weights=np.stack([((rew==r)*b).mean(0) for r in [1.,-.5,-1.]])
            sig=(z['mod']*weights[:,None,:]).sum(0)
            sig-=sig.mean(1,keepdims=True)
            g=-(sig*z['trace']).mean(1)
            u=matched(g,m)
            n=save_child(m,p,f,k,u)
            pred=run(m,dc)[0]
            np.save(f/(k+'.npy'),pred)
            res[k]=dict(score=metrics(pred,dv),vs_off=contrast(pred,base,dv),changed=n,rms=rms(u),raw=rms(g),
                sup_cos=float(g@z['sup']/np.linalg.norm(g)/np.linalg.norm(z['sup'])))
            save(f/'progress.json',res)
            print(s,k,res[k]['vs_off'],flush=True)
        save(f/'done.json',res)
        del m
if __name__=='__main__':main()
