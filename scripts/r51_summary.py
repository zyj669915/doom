"""Post-hoc matched scoring only."""
import json, numpy as np
from pathlib import Path
d=Path('runs/r51')
r=json.loads((d/'rgb.json').read_text())
y=json.loads((d/'replay.json').read_text())
s=np.array([a['cls']=='side' for a in r])
t=np.sign([159.5-a['true_x'] for a in r])
p=np.array([a['p']>=.5 for a in r])
rightcue=np.sign([160-a['x'] for a in r])==t
a,b=[np.array(y[k]['y']) for k in ('original','cue')]
print('uncued max delta',max(abs((a-b)[~p])))
for label,sel in [('all',s),('correct cue',s&p&rightcue),('incorrect cue',s&p&~rightcue),('empty',np.array([a['cls']=='empty' for a in r])),('center',np.array([a['cls']=='center' for a in r]))]:
    if label in ('empty','center'):
        print(label,'false turns before/after',sum(abs(a[sel])>=.8),sum(abs(b[sel])>=.8))
        continue
    v,w=(a*t)[sel],(b*t)[sel]
    print(label,len(v),'gain/loss sign',sum((v<=0)&(w>0)),sum((v>0)&(w<=0)),'effective before/after',sum(v>=.8),sum(w>=.8),'absolute before/after',sum(abs(v)>=.8),sum(abs(w)>=.8))

