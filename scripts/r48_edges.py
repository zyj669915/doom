from r40_paths import structure
from r48_inventory import F
import numpy as np
z=np.load('runs/r46/edges.npz')
s=structure();w=s['W'];t=s['sup']
v=np.isin(t,['ol_intrinsic','visual_projection','ol_sensory','visual_centrifugal'])
dest=np.zeros(w.shape[0]);dest[s['dna']]=1
a=abs(w);score=np.zeros(len(dest))
for i in range(5):
    dest=a.T@dest
    score+=dest
r=np.repeat(np.arange(len(dest),dtype='i'),np.diff(w.indptr))
b=score[r]*abs(w.data)*v[w.indices]
b[z['pos']]=0
idx=np.argpartition(b,-45000)[-45000:]
assert b[idx].min()>0
k=np.r_[z['pos'],idx]
assert len(np.unique(k))==130000
np.savez(F/'edges.npz',pos=k,source=w.indices[k],target=r[k],original=w.data[k])
print(len(k),np.unique(t[w.indices[idx]],return_counts=True))
