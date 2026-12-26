from r46_train import *
verify()
f=F/'repeat';f.mkdir(exist_ok=True)
p=F/'verified/sup.npz'
k=len(np.load(F/'candidate.npz')['indices'])
z=np.load(F/'train_edges.npz')
np.savez(f/'edges.npz',**{q:z[q][:k] for q in z.files})
m=Fast(p,f/'edges.npz')
log=json.loads((F/'done.json').read_text())
tc=mix(cached('pairs'),cached('train'),log['stop'])
dc=cached('dev')
_,(_,dv)=data(P)
target=np.r_[np.tile([1,-1],10),np.zeros(12)]
ys,j,_=m.calc(tc,np.arange(len(target)))
np.testing.assert_allclose(ys,np.load(F/'sup_out.npz')['train'],atol=1e-5)
pi=policy(ys)
mods=np.load(F/'draws.npz')['mods']
results={}
for seed in [11,23]:
    rng=np.random.default_rng(seed)
    a=(rng.random((128,len(target),1))>pi.cumsum(1)[None]).sum(2).clip(0,2)
    rw=reward_of(a,target[None]+1)
    factor=(SLOPES[a]-pi@SLOPES)/TEMP
    def signal(r):return sum(z*((r==v)*factor).mean(0) for z,v in zip(mods,[1.,-.5,-1.]))
    for tag,delta in [('dan',signal(rw)),('unpaired',signal(rng.permuted(rw,axis=0))),('scalar',(rw*factor).mean(0))]:
        g=(j*m.g0[:,None])@delta
        du=np.clip(.06*g/rms(g),-.2,.2).astype('f')
        name=tag+str(seed)
        rec=checked(m,p,f/(name+'.npz'),du)
        assert np.all((m.gain()>=.04)&(m.gain()<=6.))
        dev=run(m,dc)[0]
        rec.update(dev=metrics(dev,dv),rms=rms(du))
        np.save(f/(name+'.npy'),dev)
        results[name]=rec
        save(f/'progress.json',results)
        print(name,rec['dev']['effective'],flush=True)
save(f/'done.json',results)
