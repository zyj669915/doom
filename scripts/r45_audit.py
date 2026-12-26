"""R45 offline projection and panel audit. Never imports a decision policy."""
from r37_data import sensor,eye_directions,DEFAULT_ROOT
from pathlib import Path
import numpy as np,json
from collections import Counter
d=eye_directions(DEFAULT_ROOT,1771)
M,v=sensor(d,4)
x=np.arange(76800)%320
u=M@x
assert np.allclose((M@np.ones(len(x)))[v],1)
assert ((u[v]<159.5)==(d[v,1]>0)).all()
doc=json.loads(Path('runs/r41/panel/seq.json').read_text())
out=dict(active=int(v.sum()),left=int(sum(v&(u<159.5))),right=int(sum(v&(u>=159.5))),covered=float(np.mean(M.getnnz(axis=0)>0)))
for split,rows in doc['samples'].items():
    groups={};maps={};routes={};hits=[];changes=multi=wrong=0
    for w in rows:
        if w['cls'] not in ('left','right'):continue
        p=Path(doc['episodes'][w['stem']]['path'])
        win=json.loads(p.read_text(encoding='utf-8-sig'))[w['start']+4:w['start']+8]
        obj=win[-1]['objects'][0]
        changes+=int(np.ptp([r['yaw'] for r in win])>1e-4)
        multi+=int(any(len(r['objects'])>1 for r in win))
        for g,k in [(groups,(w['ep'],obj['id'])),(maps,str(w['map'])),(routes,str(w['route']))]:
            g.setdefault(k,Counter())[w['cls']]+=1
        with np.load(p.with_suffix('.npz')) as z:
            a=z['masks'][w['start']+7]==obj['value']
        assert a.sum()==obj['area']
        q=M@a.ravel().astype('f')
        hits.append(int(sum(q>=.5)))
        wrong+=int(not q.any() or ((u@q/q.sum()<159.5)!=(w['cls']=='left')))
    out[split]=dict(n=len(hits),yaw_changed=changes,multi=multi,paired=sum(len(t)==2 for t in groups.values()),maps=maps,routes=routes,half_filled_min_median_max=[min(hits),float(np.median(hits)),max(hits)],mask_side_error=wrong)
print(out)
f=Path('runs/r45');f.mkdir(exist_ok=True)
(f/'audit.json').write_text(json.dumps(out,indent=2))
