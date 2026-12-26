"""Read-only audit. Columns are source, destination, graph edges, R37 selected edges."""
from probe_visual_target import read_graph,DEFAULT_ROOT
from r37_brain import ColourConnectome
import numpy as np
g,m=read_graph(DEFAULT_ROOT)
net=ColourConnectome()
assert np.array_equal(net.body_ids,g['neuron_body_id'])
t=np.array(m['strings']['type'])[g['neuron_type']]
w=net.W
z=np.load('runs/r37/full4/sensitivity.npz')
a,b=z['source'],z['target']
groups={k:np.flatnonzero(np.char.startswith(t,k)) for k in ['KC','KCg-d','PAM','PPL1','MBON','LC10a','LC11','AOTU019','AOTU025','AOTU','DNa02','PFL3']}
groups['VP']=np.flatnonzero(np.array(m['strings']['superclass'])[g['neuron_superclass']]=='visual_projection')
groups['preDN']=np.unique(w[groups['DNa02']].indices)
for x,y in [('LC10a','AOTU019'),('LC10a','AOTU025'),('AOTU019','DNa02'),('AOTU025','DNa02'),('KC','MBON'),('KCg-d','MBON'),('PAM','MBON'),('PPL1','MBON'),('VP','KCg-d'),('LC10a','AOTU'),('AOTU','DNa02'),('AOTU','preDN'),('PFL3','DNa02'),('MBON','preDN'),('preDN','DNa02')]:
    i,j=groups[x],groups[y]
    print(x,y,w[j][:,i].nnz,(np.isin(a,i)&np.isin(b,j)).sum())
print('DAN',[(k,len(v),int((g['neuron_nt'][v]==5).sum())) for k,v in groups.items() if k in ('PAM','PPL1')])

