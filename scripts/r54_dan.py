from r54_train import *
from r41_dan import feedback
from r53_fit import setbrain
ED=Path('runs/r41/dan-11/edges.npz')
def main():
    waitfile(Q/'trained.txt')
    p=Q/'sup.npz'
    m=Fast(p,ED)
    assert m.E==407
    mapping=json.loads(ED.with_name('mapping.json').read_text())
    rng=np.random.default_rng(5401)
    gs={'paired':[],'unpaired':[]}
    for i in [2,6,9,14,16,21]:
        z=np.load(Q/f'cache{i}.npz')
        c=np.broadcast_to(z['a'],(4,*z['a'].shape)),z['b'],z['mask']
        y,_,e=m.calc(c,np.arange(32),jac=False,trace=True)
        err=np.load(Q/'roll'/f'{i}.npz')['err']
        move=np.where(abs(y)>=.8,2*np.sign(y),0)
        reward=np.where(abs(err)<=1.35,np.where(move==0,1.,-1.),np.where(abs(err-move)<abs(err),1.,-1.))
        for name,r in [('paired',reward),('unpaired',reward[rng.permutation(32)])]:
            mod=feedback(m,m.last,r,mapping)
            gs[name].append(-e*mod)
            np.savez(Q/f'{name}{i}.npz',reward=r,y=y,mod=mod,eligibility=e)
        print(i,round(reward.mean(),3),float(np.max(abs(e))),flush=True)
    for name,g in gs.items():
        mat=np.hstack(g).mean(1)
        assert np.linalg.norm(mat)>0
        u=np.clip(.08*mat/np.sqrt(np.mean(mat**2)),-.25,.25).astype('f')
        print(name,checked(m,p,Q/(name+'.npz'),u),flush=True)
    zz=[dict(np.load(Q/f'cache{i}.npz')) for i in [4,10,18]]
    out={}
    for name,path in [('frozen',P)]+[(k,Q/(k+'.npz')) for k in ['sup','paired','unpaired','labelperm']]:
        setbrain(m,path)
        out[name]=np.concatenate([replay(m,(z['a'],z['b'],z['mask'])).sum(0) for z in zz])
        print(name,float(np.max(abs(out[name]-out.get('sup',out[name])))),flush=True)
    np.savez(Q/'check.npz',**out)
if __name__=='__main__':main()
