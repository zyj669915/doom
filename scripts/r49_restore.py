"""Causal development replay restoring blocks to R37 weights. No fitting."""
from r49_fit import *
m=Fast(PARENT,F/'sup_edges.npz')
ref=SimpleNamespace(W=m.raw.copy());apply_checkpoint(ref,BASE)
cur=SimpleNamespace(W=m.raw.copy());apply_checkpoint(cur,PARENT)
ix=np.flatnonzero(cur.W.data!=ref.W.data)
assert np.isin(ix,m.pos).all()
down=np.isin(m.tar,m.dst)
dev=[dict(np.load(F/f'batch/dev{i}.npz')) for i in range(5)]
dv=records('dev')
s=labels(dv)!=0
out={}
for key,mask in [('restore_incoming',down),('restore_other',~down)]:
    m.net.W.data[m.pos]=cur.W.data[m.pos]
    m.net.W.data[m.pos[mask]]=ref.W.data[m.pos[mask]]
    assert (m.net.W.data*m.raw.data>0).all()
    y=np.hstack([replay(m,(a['a'],a['b'],a['mask'])) for a in dev])
    np.save(G/(key+'.npy'),y)
    out[key]=dict(n_edges=int(mask.sum()),score=score(y.sum(0),dv),side_mean=float(y[:,s].sum(0).mean()),side_std=float(y[:,s].sum(0).std()),
      ratio=float(abs(y[:,s].sum(0)).sum()/abs(y[:,s]).sum()),per_step_mean=y[:,s].mean(1).tolist())
    print(key,out[key]['side_mean'],out[key]['side_std'],flush=True)
save(G/'restore.json',out)
