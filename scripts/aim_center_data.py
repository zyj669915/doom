from aim_grad import *

def cache():
    root=Path("runs/r34-center-data")
    root.mkdir(exist_ok=True)
    net,rt,dst,raw=init(BASE)
    rt.W=Batch(rt.W)
    frames=[]; labels=[]
    for name in list(ROSTER.values())+['marine','blue','empty']:
        if name in ROSTER.values():
            z=load_npz(Path('runs/r34-centers')/(name+'.npz'))
            by_image={}
            for f,a in zip(z['frames'],z['angles']):
                if name=='Spectre' and abs(a*5-round(a*5))>.18:continue
                by_image.setdefault(f.tobytes(),[]).append(float(a))
            for b,angles in by_image.items():
                frames.append(np.frombuffer(b,np.uint8).reshape(240,320,3))
                labels.append([name,float(np.mean(angles))])
        else:
            z=load_npz(SWEEP/(name+'.npz'))
            for a in [-15,15]:
                frames.append(z['frames'][int(32+2*a)])
                labels.append([name,a])
    save_json(root/'labels.json',labels)
    for start in range(0,len(frames),64):
        p=root/f'{start}.npz'
        if p.exists():continue
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in frames[start:start+64])))
        lum=contrast_input(rgb,mask)
        g=np.repeat(rt.grey,len(rgb),axis=1)
        neutral=rt.grey.copy()
        for step in range(22):
            g=rt._advance(g,lum)
            neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        np.savez(p,rgb=rgb,mask=mask,proxy=proxy)
        print(start,len(frames),time.strftime('%T'),flush=True)
if __name__=='__main__': cache()
