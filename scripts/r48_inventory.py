from pathlib import Path
from collections import Counter,defaultdict
from r40_split import describe, DEV_MAPS
import json
F=Path('runs/r48')
def inventory():
    F.mkdir(exist_ok=True)
    rows=[];seen=set()
    for root in ['r37','r38/train','r40/train','r40/dev','r41/still','r41/hold','r41/sweep']:
        for p in sorted(Path('data',root).glob('m??-r*.json')):
            if not p.with_suffix('.npz').exists():continue
            for i,r in enumerate(json.loads(p.read_text(encoding='utf-8-sig'))):
                if r['map']>28 or r['hash'] in seen or r['fov']!=90 or len(r['objects'])>1:continue
                x=describe(r)
                if x['cls'] not in ('empty','side','center'):continue
                seen.add(r['hash'])
                rows.append(dict(path=str(p),idx=i,hash=r['hash'],m=r['map'],t=r['t'],obj=r['objects'][0].get('id') if r['objects'] else None,**x))
    (F/'inventory.json').write_text(json.dumps(rows))
    return rows
if __name__=='__main__':
    rows=inventory()
    for dev in [False,True]:
        for size,low,high in [(24,8,30),(16,5,35),(12,4,40)]:
            g=defaultdict(lambda:[0,0]);names=Counter();eps=set()
            for r in rows:
                if (r['m'] in DEV_MAPS)!=dev or not low<=abs(r['bearing'])<=high or r['short']<size:continue
                g[r['m'],r['name'],r['short']//32][int(r['bearing']<0)]+=1
                names[r['name']]+=1;eps.add(r['path'])
            print(dev,size,sum(map(min,g.values())),len(eps),names)
