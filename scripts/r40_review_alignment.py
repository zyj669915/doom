"""Read-only check of the original R40 seq inputs against episode labels. Run from D:/doom."""
import json,numpy as np
from pathlib import Path
from collections import Counter
from r40_split import describe
root=Path('runs/r40/seq')
e=json.loads((root/'seq.json').read_text(encoding='utf8'))['episodes']
for group in ['train','dev']:
 z=np.load(root/(group+'.npz'))
 c=Counter();d=Counter()
 for st,s,k in zip(z['stem'],z['start'],z['cls']):
  ep=e[st]; p=Path('data/r40')/group/(ep['name']+'.json')
  w=json.loads(p.read_text(encoding='utf-8-sig'))[s:s+8]
  last=describe(w[-1])
  lab=lambda x:x['cls'] if x['cls']!='side' else ('left' if x['bearing']>0 else 'right')
  c[(str(k),lab(last))]+=1
  if k in ('left','right'):
   d['sides']+=1;d['route'+str(ep['route'])]+=1
   for j in (0,3,7):
    a=describe(w[j]);d[(j,lab(a))]+=1;d[(j,'match')]+=int(lab(a)==k)
 print(group,c,d)

from r40_paths import structure
net = structure()
w,p,d,m = (net[k] for k in ('W','pre','dna','mbon'))
a=w[p][:,m]
b=w[d][:,p]
print('MBON count, sending MBON, receiving preDN, MBON to preDN edges, preDN to DNa02 edges, two-hop walks, direct edges')
print(len(m),len(np.unique(a.indices)),len(np.unique(a.nonzero()[0])),a.nnz,b.nnz,int(np.diff(a.indptr)@np.bincount(b.indices,minlength=len(p))),w[d][:,m].nnz)
