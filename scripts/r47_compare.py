"""Matched transitions on development frames, independent of training."""
from pathlib import Path
import numpy as np,json
f=Path('runs/r47')
d=np.load('runs/r41/panel/dev.npz')
t=d['action'].astype(int)-1
s=t!=0
def read(k):return np.load(f/(k+'_out.npz'))['dev']
def a(y):return np.where(abs(y)>=.8,np.sign(y),0)
base=read('sup')
scores=json.loads((f/'progress.json').read_text())
out={}
for k,r in scores.items():
    y=read(k)
    m=s&(a(base)==-t)
    err=s&(a(y)==-t)
    correct=s&(a(y)==t)
    x=dict(wrong_to_hit=int(sum(m&correct)),wrong_to_stop=int(sum(m&(a(y)==0))),
        new_wrong=int(sum(err&~m)),still_wrong=int(sum(err&m)),sign_fixes=int(sum((base*t<0)&(y*t>0))),
        sign_losses=int(sum((base*t>0)&(y*t<0))),by_map={})
    for h in np.unique(d['map'][s]):
        mask=s&(d['map']==h)
        x['by_map'][str(h)]=[int(sum(mask)),int(sum(mask&correct)),int(sum(mask&err))]
    out[k]=x
    assert sum(err)==r['dev'][2] and sum(correct)==r['dev'][1]
    print(k,*r['dev'],r['metrics']['empty_turn']['hit'],r['metrics']['center_turn']['hit'],r['both'],round(r['asym'],3),list(x.values())[:6])
if (f/'done.json').exists():(f/'transitions.json').write_text(json.dumps(out,indent=1))
