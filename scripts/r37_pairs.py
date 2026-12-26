"""Secondary check using real opposite views of an actor in the same episode."""
from r37_compare import *
from functools import lru_cache
@lru_cache(None)
def episode(name):return read(Path('data/r37')/(name+'.json'))
def matched():
    group=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in gather(range(4)):
        if r['map'] not in DEV or r['kind'] not in ['left','right']:continue
        objects=episode(r['source'])[r['index']]['objects']
        m=max(objects,key=lambda d:d['area'])
        group[(r['source'],m['id'],m['name'])][r['kind']].append(r)
    pairs=[]
    for key,g in group.items():
        if len(g)!=2:continue
        options=[(l,r) for l in g['left'] for r in g['right']]
        l,r=min(options,key=lambda p:abs(p[0]['bearing']+p[1]['bearing'])+5*abs(np.log(p[0]['area']/p[1]['area'])))
        pairs.append(dict(key=key,left=l,right=r))
    return pairs
def run_pairs(path):
    pairs=matched()
    rows=[z[k] for z in pairs for k in ['left','right']]
    net,rt,dst,raw=setup()
    radius=read(path/'split.json')['radius']
    x=load_rgb(rows,radius)
    mask=np.tile(np.load(ROOT/'mask.npy'),(len(rows),1))
    proxy=visual(rt,x,mask)
    results={}
    for p in sorted((path/'adaptive').glob('*.sha256.json')):
        ck=p.parent/(p.name.split('.')[0]+'.npz')
        net.W=raw.copy()
        check(ck);apply_checkpoint(net,ck)
        a,_=run((net,rt,dst,raw),x,mask,proxy)
        y=np.clip(a,-15,15).sum(0).reshape(-1,2)
        results[ck.stem]=dict(both=int(sum((y[:,0]>=.8)&(y[:,1]<=-.8))),sign_both=int(sum((y[:,0]>0)&(y[:,1]<0))),
            ordered=int(sum(y[:,0]>y[:,1])),turns=y.tolist())
        print(ck.stem,results[ck.stem]['both'],results[ck.stem]['sign_both'],results[ck.stem]['ordered'],flush=True)
    dump(path/'pairs.json',dict(n=len(pairs),pairs=pairs,results=results))
if __name__=='__main__':run_pairs(Path(sys.argv[1]))
