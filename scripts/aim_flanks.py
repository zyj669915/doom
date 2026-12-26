from aim_grad import *
def collect():
    out=Path('runs/r34-flanks')
    out.mkdir(exist_ok=True)
    net,rt,dst,raw=init(BASE)
    rt.W=Batch(rt.W)
    frames=[]; labels=[]
    for a in (15,4,9,3,6,12,2.5,5,7,10,13,3.5,4.5,8,11,14):
        for name in ROSTER.values():
            z=load_npz(SWEEP/(name+'.npz'))
            for angle in (-a,a):
                labels.append([name,angle])
                frames.append(z['frames'][int(32+2*angle)])
    save_json(out/'labels.json',labels)
    for i in range(0,len(frames),68):
        dest=out/f'{i}.npz'
        if dest.exists():continue
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in frames[i:i+68])))
        lum=contrast_input(rgb,mask)
        g=np.repeat(rt.grey,len(rgb),axis=1)
        neutral=rt.grey.copy()
        for t in range(10):
            g=rt._advance(g,lum);neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        np.savez(dest,rgb=rgb,mask=mask,proxy=proxy)
        print(i,time.strftime('%T'),flush=True)
if __name__=='__main__':collect()
