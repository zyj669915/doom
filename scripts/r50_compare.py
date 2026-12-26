from r49_fit import *
from r50_scene import D
from r46_probe import prepare
from neural_guard import check
from static_enemy import ColourConnectome
scene=json.loads((D/'scenes.json').read_text())
old={r['hash'] for r in records('train')}
seen=[bool(old.intersection(r['hashes'])) for r in scene]
print('overlap',seen,flush=True)
models={'sup':PARENT,'frozen':BASE,'permuted':F/'verified/shuffle.npz','dan':F/'verified/dan.npz',
        'endpoint':G/'endpoint.npz','temporal':G/'temporal.npz','timeperm':G/'shuffle.npz','relay':G/'relay_true.npz','random':G/'relay_random.npz'}
m=Fast(PARENT,EDGE)
a,b,mask=prepare(m,np.load(D/'frames.npy'))
np.savez(D/'cache.npz',a=a[0],b=b,mask=mask)
res={}
for k,p in models.items():
    check(p);m.net.W=m.raw.copy();apply_checkpoint(m.net,p)
    m.W=type(m.W)(m.net.W)
    y=m.calc((a,b,mask),np.arange(len(scene)*2),jac=False)[0].reshape(-1,2)
    if k in ('sup','frozen') and (D/(k+'.npz')).exists():
        np.testing.assert_allclose(y.ravel(),np.load(D/(k+'.npz'))['turn'][:4].sum(0),atol=1e-5)
    diff=y[:,0]-y[:,1];v=y*np.array([1,-1])
    res[k]=dict(order=int(sum(diff>0)),gap=float(diff.mean()),correct=int((v>0).sum()),effective=int((v>=.8).sum()),wrong=int((v<=-.8).sum()),both=int((v>=.8).all(1).sum()),new=int(sum((diff>0)&~np.array(seen))),y=y.tolist())
    save(D/'compare.json',res)
    print(k,list(res[k].values())[:-1],flush=True)
