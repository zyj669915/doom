from r53_data import *
def collect():
    g=game('more')
    ims=[]
    for k in train:
        start(g,k);g.make_action([0],10)
        for j in range(12):
            g.make_action([29])
            ims.append(g.get_state().screen_buffer.copy())
    g.close()
    ids=np.random.default_rng(532).permutation(len(ims))[:256]
    np.save(R/'more.npy',np.stack(ims)[ids])
def main():
    if not (R/'more.npy').exists():collect()
    ims=np.load(R/'more.npy')
    m=Fast(BASE,EDGE)
    for i in range(32):
        p=R/f'm{i}.npz'
        if p.exists():continue
        x=np.array([[q,-q,c,np.nan] for q,c in zip(np.roll([8,10,12,16,20,26,36,54],i),np.roll([0,3,-3,0,4,-4,0,0],i//2))],float).ravel()
        imgs=[dot(im,None if np.isnan(q) else q) for im,q in zip(np.repeat(ims[i*8:i*8+8],4,axis=0),x)]
        z=record(m,*encode(m,imgs))
        tmp=p.with_suffix('.tmp.npz');np.savez(tmp,x=x,**z);tmp.replace(p)
        print(i,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':main()
