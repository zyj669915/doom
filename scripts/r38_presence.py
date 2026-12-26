"""Exploratory response to off-axis monsters. No fitting or threshold search."""
from pathlib import Path
import json
import numpy as np
root=Path('runs/r38')
read=lambda name:json.loads((root/name).read_text(encoding='utf-8-sig'))
rows=read('exam_split.json')['rows']
side=np.array([{'left':1,'right':-1,'empty':0}[r['kind']] for r in rows])
maps=np.array([r['map'] for r in rows])
results={}
for k,rec in read('exam.json')['individual'].items():
    y=np.load(root/('test_'+k+'.npy')).clip(-15,15).sum(0)
    assert y.shape==side.shape and np.isfinite(y).all()
    assert np.isclose(np.mean((y*side)[side!=0]>=.8),rec['direct'])
    z=abs(y)
    def stats(mask):
        a=z[mask&(side!=0)]; b=z[mask&(side==0)]
        d=a[:,None]-b[None,:]
        return dict(targets=len(a),blank=len(b),react=int(sum(a>=.8)),false=int(sum(b>=.8)),auc=float(((d>0)+.5*(d==0)).mean()) if d.size else None)
    results[k]=dict(total=stats(maps>0),by_map={str(m):stats(maps==m) for m in np.unique(maps)})
    print(k,results[k]['total'])
print(results[read('exam.json')['selected']])
(root/'presence.json').write_text(json.dumps(results,indent=2,allow_nan=False))
