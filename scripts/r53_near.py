from r53_data import *
m=Fast(BASE,EDGE)
ims=np.load(R/'more.npy')
for i in range(16):
    p=R/f'n{i}.npz'
    if p.exists():continue
    batch=ims[16*i:16*i+16]
    x=np.array([[q,-q] for q in [5.6,6,6.5,7,5.8,6.3,7.5,8]*2],float).ravel()
    imgs=[dot(im,q) for im,q in zip(np.repeat(batch,2,axis=0),x)]
    z=record(m,*encode(m,imgs))
    tmp=p.with_suffix('.tmp.npz');np.savez(tmp,x=x,**z);tmp.replace(p)
    print(i,time.strftime('%H:%M:%S'),flush=True)
