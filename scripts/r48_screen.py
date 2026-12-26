"""Train-only paired response screen. Do not load any dev responses here."""
from r48_jac import *
from probe_visual_target import read_graph,DEFAULT_ROOT
from collections import Counter
N=320
def ranking(A,B):
    # A: per-map left minus right activity, B: derivative of signed turn difference.
    def consistency(x):
        return abs(x.mean(0))/(np.sqrt((x*x).mean(0))+1.e-10)
    score=abs(B.mean(0))*consistency(B)*consistency(A)
    assert np.isfinite(score).all()
    return np.argsort(-score,kind='stable')[:2048]
def totals(signs):
    rows=records('train')
    maps=np.array([r['m'] for r in rows[:2*N:2]])
    groups=np.unique(maps)
    A=np.zeros((len(groups),130000),'f');B=np.zeros_like(A)
    for i in range(20):
        z=np.load(F/f'batch/train{i}.npz');j=z['j']
        h=z['h'];idx=slice(i*16,i*16+16)
        for k,m in enumerate(groups):
            w=((maps[idx]==m)*signs[idx]/sum(maps==m)).astype('f')
            if w.any():
                A[k]+=w@h
                B[k]+=w@(j[::2]-j[1::2])
    return A,B,groups
def choose(A,B,groups):
    res={}
    for i,m in enumerate(groups):
        keep=groups!=m
        ids=ranking(A[keep],B[keep])
        res[str(m)]=float(B[i,ids]@np.sign(B[keep].mean(0)[ids]))
    return ranking(A,B),res
def main():
    ed=np.load(F/'edges.npz')
    graph,manifest=read_graph(DEFAULT_ROOT)
    t=np.array(manifest['strings']['type'])[graph['neuron_type']]
    rng=np.random.default_rng(4802)
    signs=np.ones(N)
    flip=rng.choice([-1,1],N)
    A,B,groups=totals(signs)
    ids,loo=choose(A,B,groups)
    quota=np.r_[ids[:1024],85000+ranking(A[:,85000:],B[:,85000:])[:1024]]
    perm,p_loo=choose(*totals(flip))
    sets={'sup':ids,'quota':quota,'shuffle':perm,'legacy':np.load('runs/r46/candidate.npz')['indices']}
    r=dict(loo=loo,permuted_loo=p_loo,new=int(sum(ids>=85000)),types=dict(Counter(str(t[a])+' -> '+str(t[b]) for a,b in zip(ed['source'][ids],ed['target'][ids]))))
    for key,ix in sets.items():
        np.savez(F/(key+'_edges.npz'),**{q:ed[q][ix] for q in ed.files})
    X={key:[] for key in sets};ys=[]
    for i in range(22):
        z=np.load(F/f'batch/train{i}.npz')
        j=z['j'];ys.append(z['y'])
        for key,ix in sets.items():X[key].append(j[:,ix])
    np.savez(F/'features.npz',y=np.concatenate(ys),flip=flip,**{k:np.vstack(a) for k,a in X.items()})
    save(F/'screen.json',r)
    print(r['new'],loo,flush=True)
if __name__=='__main__':main()

