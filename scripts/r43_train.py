"""Matched offline DAN plasticity interventions with frozen MBON output pathways."""
from r42_bridge import *
from r41_dan import feedback
OUT=Path('runs/r43')
ED=ROOT/'dan-11/edges.npz'
mapping=json.loads((ROOT/'dan-11/mapping.json').read_text())
def rms(x):return float(np.sqrt(np.mean(x*x)))
def collect(m,tc,tr,seed):
    y,jac,trace,mods=[],[],[],[]
    for i in range(0,len(tr['cls']),32):
        ids=np.arange(i,min(i+32,len(tr['cls'])))
        z,j,e=m.calc(tc,ids,trace=True)
        h=m.last.copy()
        y.append(z);jac.append(j);trace.append(e)
        mods.append(np.stack([feedback(m,h,np.full(len(ids),r),mapping) for r in [1.,-.5,-1.]]))
        assert np.array_equal(h,m.last)
        if i==0:assert abs(feedback(m,h,np.zeros(len(ids)),mapping)).max()<1e-7
    y=np.concatenate(y)
    J=np.concatenate(jac,axis=1).astype(float)*m.g0[:,None]
    e=np.concatenate(trace,axis=1).astype(float)
    mod=np.concatenate(mods,axis=2).astype(float)
    pi=policy(y)
    t=tr['action'].astype(int)
    rs=np.stack([reward_of(np.full(len(t),k),t) for k in range(3)],axis=1)
    prob=np.stack([(pi*(rs==r)).sum(1) for r in [1.,-.5,-1.]])
    np.testing.assert_allclose(prob.sum(0),1)
    shuffle=np.random.default_rng(seed).permutation(len(t))
    sup=(J@((SLOPES[t]-pi@SLOPES)/TEMP))/len(t)
    return dict(y=y,trace=e,mod=mod,prob=prob,perm=shuffle,sup=sup)
def update(g,r):
    assert rms(g)>0
    return np.clip(g*r/rms(g),-.2,.2).astype('f')
def save_child(m,p,f,tag,u):
    path=f/(tag+'.npz')
    m.u=u;m.apply()
    overlap,_=save_model_npz(m,p,path)
    assert overlap==407
    from types import SimpleNamespace
    v=SimpleNamespace(W=m.raw.copy())
    apply_checkpoint(v,path)
    assert np.array_equal(v.W.indices,m.raw.indices) and np.array_equal(v.W.indptr,m.raw.indptr)
    np.testing.assert_allclose(v.W.data,m.net.W.data,atol=0,rtol=2e-6)
    assert (v.W.data*m.raw.data>0).all()
    base=SimpleNamespace(W=m.raw.copy())
    apply_checkpoint(base,p)
    changed=np.flatnonzero(v.W.data!=base.W.data)
    assert np.isin(changed,m.pos).all()
    return int(len(changed))

def main():
    for p,h in json.loads((R/'input.json').read_text()).items():assert sha(Path(p))==h
    assert sha(ED)==json.loads((MB/'config.json').read_text())['edges']
    doc,(tr,dv)=data(P)
    tc,dc=cache('train'),cache('dev')
    for seed in seeds:
        f=OUT/str(seed);f.mkdir(exist_ok=True,parents=True)
        if (f/'done.json').exists():continue
        p=R/f'seed{seed}'/'Eoff_subset61.npz'
        m=Fast(p,ED)
        assert m.E==407 and len(np.unique(m.pos))==407
        initial=m.net.W.data.copy()
        target=rms(np.load(MB/f'{seed}-E/u6.npy')-np.load(MB/f'{seed}-Eoff/u6.npy'))
        path=f/'trial.npz'
        if not path.exists():
            np.savez(path,**collect(m,tc,tr,seed),parent_hash=sha(p))
        z=dict(np.load(path));assert str(z['parent_hash'])==sha(p)
        res=dict(parent=sha(p),seed=seed,target_rms=target,models={},pairs={})
        probs=z['prob']
        updates={'off':np.zeros(407,'f'),'supervised':update(z['sup'],target)}
        for rule in ['abs','signed','abs_center','signed_center']:
            e=abs(z['trace']) if rule.startswith('abs') else z['trace']
            for key,prob in [(rule,probs),(rule+'_shuffled',probs[:,z['perm']])]:
                signal=(z['mod']*prob[:,None,:]).sum(0)
                if rule.endswith('center'):signal-=signal.mean(1,keepdims=True)
                updates[key]=update(-(signal*e).mean(1),target)
        print(seed,'prepared',target,time.strftime('%T'),flush=True)
        predictions={}
        for tag,u in updates.items():
            u=np.clip(u,np.log(.04/m.g0),np.log(6/m.g0))
            n=save_child(m,p,f,tag,u)
            diff=np.flatnonzero(m.net.W.data!=initial)
            assert np.isin(diff,m.pos).all()
            pred=run(m,dc)[0]
            if tag=='off':
                np.testing.assert_allclose(pred,np.load(p.with_suffix('.npy')),atol=1e-5)
            predictions[tag]=pred
            np.save(f/(tag+'.npy'),pred)
            rec=metrics(pred,dv)
            res['models'][tag]=dict(score=rec,changed_edges=n,down=int(sum(u<0)),up=int(sum(u>0)),
                rms=rms(u),vs_off=contrast(pred,predictions['off'],dv))
            if tag.endswith('_shuffled'):
                k=tag[:-9];a=updates[k].astype(float);b=u.astype(float)
                res['pairs'][k]=dict(cos=float(a@b/np.linalg.norm(a)/np.linalg.norm(b)),
                    comparison=contrast(predictions[k],pred,dv))
            save(f/'progress.json',res)
            print(seed,tag,n,rec['effective']['hit'],time.strftime('%T'),flush=True)
        save(f/'done.json',res)
if __name__=='__main__':main()

