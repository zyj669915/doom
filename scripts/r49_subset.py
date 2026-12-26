"""Exploratory within-group and per-map comparisons. No weight changes."""
from r49_trace import *
ix=np.load(G/'groups.npz')
tag='sup'
maps=np.array([r['m'] for r in records('dev')[:96:2]])
def stack(group):
    return np.vstack([np.load(G/f'{tag}{i}.npz')[group+'4'] for i in [5,6,0,1,2]])
def measure(x):
    d=x[::2].astype(float)-x[1::2]
    a=d[:32];b=d[32:]
    gram=a@a.T
    pred=b@a.T@np.linalg.solve(gram+.1*np.diag(gram).mean()*np.eye(32),np.ones(32))
    return dict(hits=int(sum(pred>0)),n=x.shape[1],maps={str(m):[int(sum(maps==m)),int(sum(pred[maps==m]>0))] for m in np.unique(maps)})
out={}
for k in ['central','pre','projection']:
    a=stack(k)
    out[k]=measure(a)
    for other in ['central','pre','projection']:
        if k==other:continue
        mask=np.isin(ix[k],ix[other])
        if mask.any() and not mask.all():
            out[k+' in '+other]=measure(a[:,mask])
            out[k+' excluding '+other]=measure(a[:,~mask])
save(G/'subset.json',out)
for k,v in out.items():print(k,v['n'],v['hits'],v['maps'])

