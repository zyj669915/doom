"""Training-only local sensitivity audit. No model or label-dependent action at inference."""
from r44_action import *
_,(tr,_)=data(P)
f=D/'vision'
z=np.load(f/'jac.npz');J=z['J'];y=z['y']
ed=np.load(f/'edges.npz')
p=np.load('runs/r37/full4/adaptive/calibrated.npz')
g=dict(zip(zip(p['target'],p['source']),p['gain']))
g0=np.array([g.get(key,1.) for key in zip(ed['target'],ed['source'])])
left=tr['cls']=='left';right=tr['cls']=='right'
def gap(a):return float(a[left].mean()-a[right].mean())
res={}
for k,m in [('early',np.arange(321)<317),('late',np.arange(321)>=317),('joint',np.ones(321,bool))]:
    j=J[:,m]
    c=j[left].mean(0)-j[right].mean(0)
    u=np.where(c>0,6.,.04)/g0[m]-1
    pred=np.load(f/(k+'_train.npy'))
    delta=pred-y
    res[k]=dict(common_fraction=float(np.sum(j.mean(0)**2)/np.mean((j*j).sum(1))),
        original_gap=gap(y),linear_box_max_gap=gap(y)+float(c@u),trained_gap=gap(pred),
        delta_mean=float(delta.mean()),delta_std=float(delta.std()))
print(res)
save(f/'diagnostic.json',res)
