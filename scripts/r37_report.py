"""Produce a human-readable comparison with map-clustered descriptive uncertainty."""
from r37_diagnostics import *
import hashlib
def build(path):
    sp=read(path/'split.json')
    target=np.sign([r['bearing'] for r in sp['dev']])
    maps=np.array([r['map'] for r in sp['dev']])
    weights={}
    scores={}
    for name in ['calibrated','supervised','reward_11','reward_23','reward_47','shuffled','regress','balanced']:
        folder=path/'adaptive'
        if not (folder/(name+'.json')).exists():continue
        model=folder/(name+'.npz')
        with np.load(model) as z:
            assert set(z.files)=={'source','target','original','gain'} and np.all(z['gain']>0)
            k=np.stack([z['source'],z['target']],1)
            if weights:assert np.array_equal(k,ref)
            else:ref=k
        weights[name]=hashlib.sha256(model.read_bytes()).hexdigest()
        y=np.load(folder/(name+'_outputs.npz'))['dev'].clip(-15,15).sum(0)
        scores[name]=np.stack([(target*y>0),(target*y>0)&(abs(y)>=.8),abs(y)>=.8,np.where(target==0,abs(y)<.8,(target*y>0)&(abs(y)>=.8))],1).astype(float)
    keys=['sign','direct','false_turn','all_correct']
    cond=np.stack([target!=0,target!=0,target==0,np.ones(len(maps),bool)],1)
    score=lambda x:((x*cond).sum(0)/cond.sum(0)).tolist()
    data=dict(names=keys,hashes=weights,individual={n:score(x) for n,x in scores.items()})
    if 'reward_47' in scores:
        r=np.mean([scores['reward_'+str(s)] for s in [11,23,47]],axis=0)
        data['mean_reward']=score(r)
        delta=scores['supervised']-r
        ids=np.unique(maps)
        num=np.stack([(delta*cond)[maps==i].sum(0) for i in ids])
        den=np.stack([cond[maps==i].sum(0) for i in ids])
        draws=np.random.default_rng(3702).integers(0,len(ids),(10000,len(ids)))
        D=den[draws].sum(1)
        samples=num[draws].sum(1)[np.all(D>0,axis=1)]/D[np.all(D>0,axis=1)]
        data['supervised_minus_reward']=score(delta)
        data['descriptive_map_bootstrap_2.5_97.5']=np.percentile(samples,[2.5,97.5],axis=0).tolist()
    dump(path/'comparison.json',data)
    print({k:v for k,v in data.items() if k!='hashes'})
if __name__=='__main__':build(Path(sys.argv[1]))

