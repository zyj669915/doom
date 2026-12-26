"""Analysis only. No diagnostic model is saved or used for game control."""
from r37_brain import *
from collections import Counter
from scipy.linalg import solve
def diagnostic(path):
    sp=read(path/'split.json')
    tr=sp['train'];dev=sp['dev']
    rows=gather(range(4))
    sizes={};names=set(r['name'] for r in tr)
    for k,part in [('train',tr),('dev',dev)]:
        sizes[k]={str(m):dict(Counter(r['kind'] for r in part if r['map']==m)) for m in sorted(set(r['map'] for r in part))}
    out=dict(maps=sizes,total_raw=sum(len(read(f)) for f in Path('data/r37').glob('m??-r?.json')),
             unique=len(rows),conditions=Counter(r['kind'] for r in rows),
             train_types=Counter(r['name'] for r in tr),dev_types=Counter(r['name'] for r in dev),
             input_checks={},arms={})
    assert set(r['map'] for r in tr).isdisjoint(r['map'] for r in dev)
    for radius in (0,2,4,6):
        f=load_rgb(tr+dev,radius)
        X=f[:,:,1]*.65+f[:,:,2]*.35
        a=np.array([r['bearing'] for r in tr+dev])
        u=X[:len(tr)][a[:len(tr)]!=0];v=X[len(tr):][a[len(tr):]!=0]
        y=np.sign(a[:len(tr)][a[:len(tr)]!=0]);target=np.sign(a[len(tr):][a[len(tr):]!=0])
        mu=u.mean(0);u=u-mu;v=v-mu
        M=u@u.T
        fit=solve(M+np.eye(len(u))*np.trace(M)/len(u),y,assume_a='pos')
        out['input_checks'][str(radius)]=float(np.mean((v@u.T@fit)*target>0))
    test=np.array([r['bearing'] for r in dev]);maps=np.array([r['map'] for r in dev])
    seen=np.array([r['name'] in names for r in dev])
    for p in sorted((path/'adaptive').glob('*_outputs.npz')):
        model=p.stem[:-8];d=read(p.with_name(model+'.json'))
        y=np.clip(np.load(p)['dev'],-15,15).sum(0)
        hits=(test*y>0)&(abs(y)>=.8)
        def stats(mask):
            sub=mask&(test!=0)
            return dict(n=int(sub.sum()),correct=int(sum(hits&sub)),sign=int(sum(sub&(y*test>0))),
                        left=int(sum(sub&(test>0))),empty=int(sum(mask&(test==0))),
                        false=int(sum(mask&(test==0)&(abs(y)>=.8))))
        out['arms'][model]=dict(dev=d['dev'],train=d['train'],seen=stats(seen),unseen=stats(~seen),
            maps={str(m):stats(maps==m) for m in np.unique(maps)})
    dump(path/'summary.json',out)
    print('counts',out['total_raw'],out['conditions'],'diagnostic',out['input_checks'])
    for k,m in out['arms'].items():
        print(k,*(round(m[q][a],3) for q in ['train','dev'] for a in ['all_correct','direct','false_turn']),m['seen']['correct'],m['unseen']['correct'])
if __name__=='__main__':diagnostic(Path(sys.argv[1]))
