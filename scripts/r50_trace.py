from r49_trace import *
from r50_scene import D
from r37_data import sensor,retina
from r49_fit import PARENT
import hashlib
m=Fast(PARENT,F/'sup_edges.npz')
g=groups(m)
frames=np.load(D/'frames.npy')
M,mask=sensor(m.net.directions,4)
a=np.stack([retina(M,mask,x) for x in frames])
for tag,p in [('sup',PARENT),('frozen',BASE)]:
    m.net.W=m.raw.copy();apply_checkpoint(m.net,p)
    m.W=type(m.W)(m.net.W)
    z=trace(m,a,mask,g)
    np.savez(D/(tag+'.npz'),rgb=a,**z)
    y=z['turn'][:4].sum(0).reshape(-1,2)
    print(tag,y.tolist(),int(sum(y[:,0]>y[:,1])),flush=True)
