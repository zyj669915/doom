from r53_data import *
from r48_jac import batchdata
m=Fast(BASE,EDGE)
if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
rows=records('train')
for i in reversed(range(20)):
    p=R/f'neg{i}.npz'
    if p.exists():break
    a,b,mask=batchdata(m,rows[32*i:32*i+32])
    res=record(m,a[0],b,mask)
    tmp=p.with_suffix('.tmp.npz')
    np.savez(tmp,j=res['j'].sum(0),y=res['y'].sum(0))
    if p.exists() or (R/f'neg{i-1}.npz').exists():break
    tmp.rename(p)
    print(i,time.strftime('%H:%M:%S'),flush=True)
