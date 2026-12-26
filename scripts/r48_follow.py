"""Exploratory sensitivity checks, no new fitting on development labels."""
from r48_train import *
tr,dv=records('train'),records('dev')
z=np.load(F/'features.npz')
dc=[]
for i in range(5):
    c=np.load(F/f'batch/dev{i}.npz')
    dc.append((np.stack([c['a']]*4),c['b'],c['mask']))
m=Fast(BASE,F/'sup_edges.npz')
sup=fit(z['y'],z['sup'],tr,labels(tr))
out={}
def evaluate(tag,u):
    model=checked(m,BASE,F/(tag+'.npz'),u)
    assert np.all((m.gain()>=.04)&(m.gain()<=6.))
    y=np.concatenate([m.calc(c,np.arange(32),jac=False)[0] for c in dc])
    np.save(F/(tag+'.npy'),y)
    out[tag]=dict(**score(y,dv),**model)
    save(F/'follow.json',out)
    print(tag,out[tag]['direction'],out[tag]['effective'],out[tag]['wrong'],out[tag]['correct'],flush=True)
evaluate('uniform',fit(z['y'],z['sup'],tr,labels(tr),uniform=True))
for s in [4811,4823]:
    arms=reward(m,sup,tr,s)
    for k in ['dan','scalar','unpaired']:
        evaluate(k+str(s),arms[k])
save(F/'follow_done.json',out)
