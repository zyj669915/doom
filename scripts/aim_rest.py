"""Static equilibrium and neural gain sensitivities for braking."""
from aim_grad import *

def cache(out):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(BASE)
    rt.W=Batch(rt.W)
    frames=[];label=[]
    for k in [*ROSTER.values(),'marine','blue','empty']:
        z=load_npz(SWEEP/(k+'.npz'))
        for a in ([-2,-1.5,-1,-.5,0,.5,1,1.5,2] if k in ROSTER.values() else [-15,15]):
            frames.append(z['frames'][int(32+2*a)])
            label.append([k,a])
    save_json(out/'labels.json',label)
    for start in range(0,len(frames),54):
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in frames[start:start+54])))
        lum=contrast_input(rgb,mask)
        g=np.repeat(rt.grey,len(rgb),axis=1)
        neutral=rt.grey.copy()
        for step in range(20):
            g=rt._advance(g,lum)
            neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
            if step==19:
                proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
                np.savez(out/f'{start}.npz',rgb=rgb,mask=mask,proxy=proxy)
            if step%7==0: print(start,step,time.strftime('%T'),flush=True)
if __name__=='__main__': cache(Path('runs/r34-rest'))
