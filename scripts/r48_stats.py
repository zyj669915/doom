from r48_inventory import *
import numpy as np
def stats(rows):
    r=[x for x in rows if x['cls']=='side']
    d=[x['distance'] for x in r if 'distance' in x]
    same=0;strict=0;verified=[]
    for a,b in zip(r[::2],r[1::2]):
        assert a['bearing']>0>b['bearing'] and (a['m'],a['name'])==(b['m'],b['name'])
        if a['path']!=b['path'] or a['obj'] is None or a['obj']!=b['obj']:continue
        same+=1
        l,h=sorted([a['idx'],b['idx']])
        w=json.loads(Path(a['path']).read_text(encoding='utf-8-sig'))[l:h+1]
        if not all('camera' in t and 'keys' in t and not t['keys'] for t in w):continue
        if 'distance' in a and b['t']!=a['t'] and abs(b['t']-a['t'])!=4*(h-l):continue
        if np.ptp([t['camera'] for t in w],axis=0).max()>1e-4:continue
        strict+=1
        if min(a['short'],b['short'])>=24 and min(abs(a['bearing']),abs(b['bearing']))>=8 and max(abs(a['bearing']),abs(b['bearing']))<=30:verified.append(a['path'])
    return dict(pairs=len(r)//2,same=same,still=strict,r46episodes=len(set(verified)),episodes=len(set(x['path'] for x in r)),species=Counter(x['name'] for x in r),maps=Counter(x['m'] for x in r),size_bins=np.histogram([x['short'] for x in r],[12,24,56,500])[0].tolist(),distance_n=len(d),distance_range=[min(d),max(d)] if d else [],distance_bins=np.histogram(d,[0,96,192,1e6])[0].tolist())
out={k:stats(json.loads((F/(k+'.json')).read_text())) for k in ['train','dev']}
print(out);(F/'stats.json').write_text(json.dumps(out,indent=1))
