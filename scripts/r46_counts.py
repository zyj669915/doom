from pathlib import Path
import numpy as np,json
f=Path('runs/r46')
d=np.load('runs/r41/panel/dev.npz')
s=np.isin(d['cls'],['left','right'])
t=d['action'].astype(int)-1
def scores(y):
    a=np.where(abs(y)>=.8,np.sign(y),0)
    return dict(direction=int(sum(s&(np.sign(y)==t))),effective=int(sum(s&(a==t))),wrong=int(sum(s&(a==-t))),empty=int(sum((a!=0)&(d['cls']=='empty'))),center=int(sum((a!=0)&(d['cls']=='center'))),correct=int(sum(a==t)),by_map={str(i):int(sum(s&(a==t)&(d['map']==i))) for i in np.unique(d['map'][s])})
result={}
for p in sorted(f.glob('*_out.npz')):
    result[p.stem[:-4]]=scores(np.load(p)['dev'])
for p in sorted((f/'repeat').glob('*.npy')):
    result[p.stem]=scores(np.load(p))
print('side counts',np.unique(d['map'][s],return_counts=True))
for k,v in result.items():print(k,*v.values())
(f/'counts.json').write_text(json.dumps(result,indent=1))
