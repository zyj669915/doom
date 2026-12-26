"""Read-only audit of historical outputs. From project root: python scripts/r56_audit.py"""
from pathlib import Path
from collections import Counter
import json
import numpy as np

root = Path(__file__).resolve().parents[1] / 'runs'
def read(file):
    return json.loads((root / file).read_text(encoding='utf-8-sig'))

def describe(rows):
    return dict(rows=len(rows), hashes=len({r['hash'] for r in rows}),
                sources=len({r['path'] for r in rows}), maps=dict(sorted(Counter(r['m'] for r in rows).items())),
                classes=Counter(r['cls'] for r in rows), side_species=Counter(r['name'] for r in rows if r['cls']=='side'))

def main():
    result = {}
    old = {}
    for split in ['train','dev']:
        old[split] = read('r48/'+split+'.json')
        result['r48_'+split] = describe(old[split])
    splits = []
    for d in ['r55-real-enemy-trust-v2','r55-pathway-pilot-v3']:
        data,metrics = [read(d+'/'+f+'.json') for f in ['split','metrics']]
        splits.append(data)
        result[d] = {s:{k:[v[s]['effective'],v[s]['side'],v[s]['wrong'],v[s]['center']['turn'],v[s]['empty']['turn']] for k,v in metrics.items() if isinstance(v,dict) and s in v} for s in ['train','dev']}
    for s in ['train','dev']:
        rows=splits[-1][s]
        result['r55_'+s]=describe(rows)
        result['same_hash_set_'+s]={r['hash'] for r in rows}=={r['hash'] for r in splits[0][s]}
        result['r55_'+s+'_in_r48']= {k:sum(r['hash'] in {a['hash'] for a in v} for r in rows) for k,v in old.items()}
    q=root/'r54'
    rewards=[]
    for i in [2,6,9,14,16,21]:
        with np.load(q/f'paired{i}.npz') as a,np.load(q/f'unpaired{i}.npz') as b:
            x,y=a['reward'],b['reward']
            assert np.array_equal(np.sort(x),np.sort(y))
            rewards.append([i,x.size,int((x<0).sum()),int((x!=y).sum())])
    result['time_n_negative_changed']=rewards
    with np.load(q/'check.npz') as z:
        result['max_paired_unpaired']=float(np.max(abs(z['paired']-z['unpaired'])))
    actions=[]
    for i in range(24):
        with np.load(q/f'dev/{i}.npz') as z:
            actions.append(z['act'].reshape(4,8))
    a=np.stack(actions)
    result['changed_actions_vs_sup']=[int((a[:,j]!=a[:,1]).sum()) for j in range(4)]
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
