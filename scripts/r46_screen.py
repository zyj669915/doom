from r46_probe import *
import itertools
info=json.loads((F/'cases.json').read_text())
rows=[dict(np.load(F/'cache'/(r['hashes'][0]+'.npz'))) for r in info]
assert all(list(z['hashes'])==r['hashes'] for r,z in zip(info,rows))
ed=np.load(F/'edges.npz')
maps=np.array([r['map'] for r in info])
group=np.unique(maps)
W=np.stack([np.where(maps==m,1/sum(maps==m),0) for m in group]).astype('f')
j=np.stack([z['j'][:,0]-z['j'][:,1] for z in rows])
use=np.flatnonzero(np.max(abs(j),axis=0)>1e-8)
J=j[:,use].copy()
H=np.stack([z['h'][ed['source'][use]] for z in rows])
def select(a,b):
    good=((a.min(0)>0)|(a.max(0)<0))&((b.min(0)>0)|(b.max(0)<0))
    idx=np.flatnonzero(good)
    u=b.mean(0)
    ids=idx[np.argsort(-abs(u[idx]),kind='stable')[:256]]
    return ids,np.sign(u[ids])
def test(sign):
    a=(W*sign)@H;b=(W*sign)@J
    effect=[]
    for k in range(len(group)):
        m=np.arange(len(group))!=k
        idx,d=select(a[m],b[m])
        effect.append(float(b[k,idx]@d))
    return float(np.mean(effect)),effect
score,effect=test(np.ones(len(rows),'f'))
def perm(labels):
    ix=np.unique(labels,return_inverse=True)[1].ravel()
    n=int(ix.max()+1)
    signs=itertools.product([-1,1],repeat=n-1) if n<=10 else np.random.default_rng(46).choice([-1,1],size=(499,n-1))
    vals=[test(np.array([1,*v],'f')[ix])[0] for v in signs]
    return dict(count=len(vals),p=float((sum(v>=score-1e-12 for v in vals)+(n>10))/(len(vals)+(n>10))),median=float(np.median(vals)))
ix,d=select(W@H,W@J)
edge=use[ix]
g,manifest=read_graph(DEFAULT_ROOT)
types=np.array(manifest['strings']['type'])[g['neuron_type']]
res=dict(n=len(rows),maps=group.tolist(),derivative=effect,mean=score,active=len(use),candidate=len(ix),
         pair=perm(np.arange(len(rows))),route=perm([str(r['map'])+'_'+str(r['route']) for r in info]),
         top=[[str(types[ed['source'][q]]),str(types[ed['target'][q]])] for q in edge[:10]])
res['gate']=bool(len(group)>=3 and min(effect)>0 and len(edge) and max(res['pair']['p'],res['route']['p'])<=.05)
save(F/'screen.json',res)
np.savez(F/'candidate.npz',indices=edge,direction=d)
print(res)

