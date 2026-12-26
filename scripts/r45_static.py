"""Exploratory static replay. Select cells on training maps only."""
from r44_action import *
from r41_pilot import BASE
from r40_paths import structure
verify()
f=Path('runs/r45')
doc,sets=data(P)
s=structure()
dist=np.full(len(s['types']),-1)
dist[s['dna']]=0
for k in range(1,5):
    ix=np.unique(s['W'][dist==k-1].indices)
    dist[ix[dist[ix]<0]]=k
del s['net']
m=Fast(BASE,ED)
out={}
for name,x in zip(['train','dev'],sets):
    fr=Frames(P,doc,'static4')
    c=m.prepare(fr,x)
    assert all(np.array_equal(c[0][0],a) for a in c[0])
    vals=[];states=[]
    for i in range(0,len(x['cls']),32):
        ids=np.arange(i,min(i+32,len(x['cls'])))
        vals.append(m.calc(c,ids,jac=False)[0]);states.append(m.last.T.copy())
    y=np.concatenate(vals);h=np.vstack(states)
    np.save(f/(name+'_static.npy'),y)
    out[name]=metrics(y,x)
    print(name,out[name],flush=True)
    def differences():
        for a in np.unique(x['map']):
            l=(x['map']==a)&(x['cls']=='left')
            r=(x['map']==a)&(x['cls']=='right')
            if l.any() and r.any():yield h[l].mean(0)-h[r].mean(0)
    dif=np.array(list(differences()))
    if name=='train':
        score=np.abs(dif.mean(0))/(dif.std(0)+1e-4)
        score[(dist<1)|(dist>4)]=-1
        top=np.argsort(-score)[:20]
        sign=np.sign(dif.mean(0)[top])
        out['ids']=top.tolist();out['types']=s['types'][top].tolist();out['hops']=dist[top].tolist()
    out[name]['map_count']=len(dif)
    out[name]['consistent']=int(((dif[:,top]*sign>0).all(0)).sum())
    out[name]['aligned_mean_by_map']=(dif[:,top]*sign).mean(1).tolist()
    out[name]['per_cell']=(dif[:,top]*sign).tolist()
save(f/'static.json',out)
