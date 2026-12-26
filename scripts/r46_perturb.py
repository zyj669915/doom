from r46_screen import *
if not res['gate']:raise SystemExit('screen failed')
pairs,imgs=dataset()
assert pairs==info
model=Fast(BASE,F/'edges.npz')
c=prepare(model,imgs)
np.savez(F/'pairs.npz',a=c[0],b=c[1],mask=c[2])
def test_weights(indices,direction,ids):
    model.u[:]=0
    model.u[indices]=.02*direction
    model.apply()
    return model.calc(c,ids,jac=False)[0]
y=np.concatenate([z['y'] for z in rows])
results={}
for k,gid in enumerate(group):
    subset=np.arange(len(group))!=k
    sel,dirn=select((W@H)[subset],(W@J)[subset])
    ids=np.flatnonzero(np.repeat(maps==gid,2))
    v=test_weights(use[sel],dirn,ids)
    delta=(v-y[ids]).reshape(-1,2)
    diff=delta[:,0]-delta[:,1]
    results[str(gid)]=dict(predicted=.02*effect[k],measured=float(diff.mean()),individual=diff.tolist(),bias=float(delta.mean()))
    print(gid,results[str(gid)],flush=True)
save(F/'perturb.json',results)
assert all(r['measured']>0 for r in results.values())
