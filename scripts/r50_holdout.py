"""No R37 or R48 trained gain initialization. Held-out map folds, native DNa02 edges only."""
from r49_fit import *
from r50_scene import D
from static_enemy import save_npz
e=np.load(EDGE);parent=D/'unit.npz'
save_npz(parent,source=e['source'],target=e['target'],original=e['original'],gain=np.ones(len(e['source']),'f'))
m=Fast(parent,EDGE)
assert np.array_equal(m.raw.data,m.net.W.data)
sc=json.loads((D/'scenes.json').read_text())
maps=np.repeat([r['m'] for r in sc],2)
cache=np.load(D/'cache.npz')
c=np.stack([cache['a']]*4),cache['b'],cache['mask']
y,J,_=m.calc(c,np.arange(len(maps)))
t=np.tile([1,-1],len(sc))
s=t*np.repeat(np.random.default_rng(50).permutation([1,-1]*6),2)
pred={'unit':y,'direct':np.zeros_like(y),'shuffle':np.zeros_like(y)}
for gid in np.unique(maps):
    train=maps!=gid
    ids=np.flatnonzero(~train)
    for k,r in [('direct',t),('shuffle',s)]:
        u=fit(J.T[train][None].astype(float),y[train][None].astype(float),r[train],False,np.ones(m.E))
        dest=D/f'{k}_{gid}.npz'
        checked(m,parent,dest,u)
        v=SimpleNamespace(W=m.raw.copy());apply_checkpoint(v,dest)
        m.net.W.data[m.pos]=v.W.data[m.pos]
        pred[k][ids]=m.calc(c,ids,jac=False)[0]
    print(gid,pred['direct'][ids],flush=True)
out={}
for k,a in pred.items():
    v=a*t
    out[k]=dict(order=int(sum(a[::2]>a[1::2])),correct=int(sum(v>0)),effective=int(sum(v>=.8)),wrong=int(sum(v<=-.8)),both=int((v.reshape(-1,2)>=.8).all(1).sum()),y=a.tolist())
    print(k,list(out[k].values())[:-1])
save(D/'holdout.json',out)
