"""Exploratory second intervention, native central cells projecting to DNa02 inputs."""
from r49_fit import *
from r40_edges import locate
from neural_static_fit import ColourConnectome
from r48_train import fit as train
def main():
    ix=np.load(G/'groups.npz')
    w=ColourConnectome().W
    central=np.setdiff1d(ix['central'],np.union1d(ix['pre'],ix['dn']))
    target=np.setdiff1d(ix['pre'],np.union1d(ix['dn'],ix['eye']))
    a=locate(w,target,central)
    del w
    edge=dict(zip(['pos','target','source','original'],a))
    np.savez(G/'relay.npz',**edge)
    print('candidate edges',len(a[0]),flush=True)
    tr=records('train')
    rows=[tr[i] for i in np.load(G/'motor_ids.npy')]
    dv=records('dev')
    z=[dict(np.load(G/f'current{i}.npz')) for i in range(3)]
    dev=[dict(np.load(F/f'batch/dev{i}.npz')) for i in range(5)]
    path=G/'relay_jac.npz'
    if not path.exists():
        m=Fast(PARENT,G/'relay.npz')
        js=[]
        for r in z:
            y,j,_=m.calc((np.stack([r['a']]*4),r['b'],r['mask']),np.arange(32))
            np.testing.assert_allclose(y,r['turn'].sum(0),atol=1e-5)
            js.append(j.T*m.g0)
        np.savez(path,J=np.vstack(js))
        del m
    J=np.load(path)['J']
    y=np.hstack([r['turn'] for r in z]).sum(0)
    t=labels(rows)
    rng=np.random.default_rng(4903)
    sh=t.copy();sh[:64]*=np.repeat(rng.permutation(np.tile([1,-1],16)),2)
    def select(target):
        diff=(J[:64:2]-J[1:64:2])*target[:64:2,None]
        val=abs(diff.mean(0))**2/(diff.std(0)+1e-12)
        return np.argsort(-val,kind='stable')[:2048]
    mainids=select(t)
    variants=[('relay_true',mainids,t),('relay_shuffle',select(sh),sh),
              ('relay_random',rng.choice(J.shape[1],len(mainids),replace=False),t)]
    log={}
    for tag,sel,lab in variants:
        ed=G/(tag+'_edges.npz')
        np.savez(ed,**{k:v[sel] for k,v in edge.items()})
        m=Fast(PARENT,ed)
        u=train(y,J[:,sel],rows,lab,uniform=True)
        u=np.clip(u,np.maximum(-.7,np.log(.04/m.g0)),np.minimum(.7,np.log(6/m.g0)))
        dest=G/(tag+'.npz')
        rec=checked(m,PARENT,dest,u)
        v=SimpleNamespace(W=m.raw.copy());apply_checkpoint(v,dest)
        m.net.W.data[m.pos]=v.W.data[m.pos]
        def signals(listing):return np.hstack([replay(m,(r['a'],r['b'],r['mask'])) for r in listing])
        pred=signals(dev);a=signals(z)
        np.savez(G/(tag+'_signals.npz'),train=a,dev=pred,u=u)
        shift=a.sum(0)-y
        rec.update(dev=score(pred.sum(0),dv),train=score(a.sum(0),rows),delta=float(np.std(shift)),max_change=float(abs(shift).max()),bias=float(np.mean(shift)),error=float(np.std(shift-J[:,sel]@np.expm1(u))))
        print(tag,rec['dev']['effective'],rec['delta'],rec['max_change'],flush=True)
        log[tag]=rec
        save(G/'relay_progress.json',log)
        del m
    save(G/'relay_done.json',log)
if __name__=='__main__':main()
