from r48_inventory import *
from scipy.optimize import linear_sum_assignment
import numpy as np
def assemble(dev):
    rows=json.loads((F/'inventory.json').read_text())
    for p in sorted((F/'fresh').glob('m*.json')):rows.extend(json.loads(p.read_text()))
    seen=set();groups=defaultdict(lambda:[[],[]]);stop=defaultdict(list)
    for r in sorted(rows,key=lambda x:'distance' not in x):
        if (r['m'] in DEV_MAPS)!=dev or r['hash'] in seen:continue
        seen.add(r['hash'])
        if r['cls'] in ('center','empty'):
            stop[r['cls']].append(r);continue
        if not 4<=abs(r['bearing'])<=40:continue
        groups[r['m'],r['name']][int(r['bearing']<0)].append(r)
    pairs=[]
    for a,b in groups.values():
        if not a or not b:continue
        cost=np.empty((len(a),len(b)))
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                ratio=max(x['short'],y['short'])/min(x['short'],y['short'])
                diff=abs(x['bearing']+y['bearing'])
                same=x['path']==y['path'] and x['obj'] is not None and x['obj']==y['obj']
                cost[i,j]=diff+10*(ratio-1)-30*same if ratio<=2 and diff<=12 else 1e6
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]<1e5:pairs.append([a[i],b[j]])
    rng=np.random.default_rng(4801)
    rng.shuffle(pairs)
    def diverse(pool,limit):
        groups=Counter();eps=Counter();out=[]
        while pool and sum(groups.values())<limit:
            def priority(p):
                a=p[0]
                return (groups[a['m'],a['name']],max(eps[x['path']] for x in p),int(a['short']<24))
            i=min(range(len(pool)),key=lambda i:priority(pool[i]))
            p=pool.pop(i);out+=p
            groups[p[0]['m'],p[0]['name']]+=1
            eps.update(x['path'] for x in p)
        return out
    print('available',dev,len(pairs),len(stop['center']))
    n=min(len(pairs),48 if dev else 320)
    data=diverse(pairs,n)
    for k in ['center','empty']:
        rng.shuffle(stop[k])
        data+=diverse([[x] for x in stop[k][:1200]],32)
    return data
if __name__=='__main__':
    for dev in [False,True]:
        x=assemble(dev)
        a=[r for r in x if r['cls']=='side']
        print(len(x),Counter(r['name'] for r in a),Counter(r['m'] for r in a),len(set(r['path'] for r in a)))
        print('same obj',sum(i['path']==j['path'] and i['obj'] is not None and i['obj']==j['obj'] for i,j in zip(a[::2],a[1::2])))
        if __import__('sys').argv[1:]==['save']:(F/('dev.json' if dev else 'train.json')).write_text(json.dumps(x))

