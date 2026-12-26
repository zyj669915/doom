from r40_split import describe,DEV_MAPS
from pathlib import Path
from collections import Counter
import numpy as np,json,hashlib
D=Path('runs/r50')
def scan():
    D.mkdir(exist_ok=True)
    pool=[]
    for root in ['data/r41/still','data/r41/hold','data/r41/sweep','runs/r46/target','runs/r48/fresh']:
        for p in sorted(Path(root).glob('m*.json')):
            seq=json.loads(p.read_text())
            fresh=root.endswith('fresh')
            for j,b in enumerate(seq):
                if b['keys']:continue
                y=b if fresh else describe(b)
                if y['n']!=1 or y['short']<12 or not 4<=abs(y['bearing'])<=40:continue
                for i in range(j-1,-1,-1):
                    a=seq[i]
                    if a['keys'] or np.max(abs(np.asarray(a['camera'])-b['camera']))>1e-4:break
                    if fresh and b['t']-a['t']!=4*(j-i):break
                    x=a if fresh else describe(a)
                    if x['n']!=1 or x['short']<12 or not 4<=abs(x['bearing'])<=40:continue
                    if root.endswith('target') and (i!=0 or j!=len(seq)-1):continue
                    oid=lambda z:z['obj'] if fresh else z['objects'][0]['id']
                    if x['name']!=y['name'] or oid(a)!=oid(b) or x['bearing']*y['bearing']>=0:continue
                    if np.ptp([q['camera'] for q in seq[i:j+1]],axis=0).max()>1e-4:continue
                    idx=[0,1] if root.endswith('target') else [i,j]
                    ang=[x['bearing'],y['bearing']];size=[x['short'],y['short']]
                    m=a['m'] if fresh else a['map']
                    strict=min(size)>=24 and min(map(abs,ang))>=8 and max(map(abs,ang))<=30
                    pool.append(dict(path=str(p),idx=idx,m=m,name=x['name'],angle=ang,size=size,strict=bool(strict),
                        dev=m in DEV_MAPS,cost=abs(sum(ang))+12*abs(np.log(size[1]/size[0]))))
    seen=set();used=set();out=[];images=[]
    for r in sorted(pool,key=lambda r:(not r['strict'],r['cost'])):
        if r['path'] in used:continue
        with np.load(Path(r['path']).with_suffix('.npz')) as z:im=z['frames'][r['idx']]
        if r['angle'][0]<0:im=im[::-1]
        hs=[hashlib.sha256(f).hexdigest() for f in im]
        if len(set(hs))<2 or seen.intersection(hs):continue
        seen.update(hs);used.add(r['path']);out.append(dict(**r,hashes=hs));images.extend(im)
    np.save(D/'frames.npy',np.stack(images))
    (D/'scenes.json').write_text(json.dumps(out,indent=1))
    print(len(out),Counter((x['dev'],x['strict']) for x in out),Counter((x['m'],x['name']) for x in out))
if __name__=='__main__':scan()
