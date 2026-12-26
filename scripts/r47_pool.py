"""Index independent single frames. No claim of same-camera pairs."""
from r40_split import describe,DEV_MAPS
from pathlib import Path
from collections import defaultdict,Counter
import json
out=Path('runs/r47')
old=json.loads(Path('runs/r41/panel/seq.json').read_text())
seen={r['hash'] for pool in old['samples'].values() for r in pool}
exclude={str(Path(r['path'])) for r in old['episodes']}
for r in json.loads(Path('runs/r46/cases.json').read_text()):
    exclude.add(str(Path(r['path'])));seen.update(r['hashes'])
pools=defaultdict(lambda:[[],[]])
for root in ['r37','r38/train','r40/train','r41/still','r41/hold','r41/sweep']:
    for p in sorted(Path('data',root).glob('m??-r*.json')):
        if str(p) in exclude or not p.with_suffix('.npz').exists():continue
        rows=json.loads(p.read_text(encoding='utf-8-sig'))
        if not rows or rows[0]['map'] in DEV_MAPS or rows[0]['map']>28:continue
        for i,r in enumerate(rows):
            if r['hash'] in seen or r['fov']!=90 or len(r['objects'])!=1:continue
            x=describe(r)
            if x['short']<24 or not 8<=abs(x['bearing'])<=30:continue
            key=(x['name'],r['map'],abs(x['bearing'])>18,x['short']>=56)
            pools[key][int(x['bearing']<0)].append(dict(path=str(p),idx=i,hash=r['hash'],name=x['name'],map=r['map'],bearing=x['bearing'],short=x['short']))
chosen=[];used=set()
for key,(l,r) in sorted(pools.items(),key=lambda kv:sum(map(len,kv[1]))):
    for a in l:
        if a['path'] in used or a['hash'] in seen:continue
        b=next((b for b in r if b['path'] not in used and b['path']!=a['path'] and b['hash'] not in seen and b['hash']!=a['hash']),None)
        if b:
            chosen.append([a,b])
            for x in [a,b]:used.add(x['path']);seen.add(x['hash'])
print(len(chosen),Counter(a['name'] for a,b in chosen),Counter(a['map'] for a,b in chosen))
(out/'supplement.json').write_text(json.dumps(chosen,indent=1))
