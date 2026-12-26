from r40_split import describe, DEV_MAPS
from pathlib import Path
import numpy as np,json
out={}
for group in ['still','hold','sweep']:
    files=list(Path('data/r41',group).glob('m??-r*.json'))
    pairs=[];n=0
    for p in files:
        rows=json.loads(p.read_text())
        if not rows or rows[0]['map'] in DEV_MAPS:continue
        n+=1
        candidates=[]
        for i,r in enumerate(rows):
            a=describe(r)
            if r['keys'] or a['n']!=1 or a['short']<24 or not 8<=abs(a['bearing'])<=30:continue
            for j,b in candidates:
                if b*a['bearing']>=0 or rows[j]['objects'][0]['id']!=r['objects'][0]['id']:continue
                w=rows[j:i+1]
                if not any(q['keys'] for q in w) and np.ptp([q['camera'] for q in w],axis=0).max()<=1e-4:
                    pairs.append([str(p),j,i]);break
            else:
                candidates.append((i,a['bearing']));continue
            break
    out[group]=dict(train_files=n,pairs=pairs)
print(out)
Path('runs/r45/pairs.json').write_text(json.dumps(out,indent=1))
