"""On-policy training rollouts from real yaw sweeps. Used only for training, never acceptance."""
from aim_grad import *

def rollout(base,out,steps=26):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(base)
    names=list(suite())
    data=np.stack([load_npz(SWEEP/(k+'.npz'))['frames'] for k in list(ROSTER.values())+['marine','blue','empty']])
    # Project each recorded image exactly as in the live loop.
    rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in data.reshape(-1,240,320,3))))
    rgb=rgb.reshape(20,65,-1,3)
    mask=mask.reshape(20,65,-1)
    init_angle=np.array([r['angle'] for r in suite().values()],float)
    angle=init_angle.copy()
    active=np.array([r['kind'] in ROSTER for r in suite().values()])
    pending=np.zeros_like(angle)
    ids=np.arange(len(names))//2
    rt.W=Batch(rt.W)
    n=len(names)
    W=Batch(net.W)
    x=net.state(n)
    g=np.repeat(rt.grey,n,axis=1)
    neutral=rt.grey.copy()
    visual=[];proxies=[];masks=[];turns=[];errors=[]
    for t in range(steps):
        ix=np.clip(np.rint(angle*2)+32,0,64).astype(int)
        frames=rgb[ids,ix];visible=mask[ids,ix]
        drive=net.drive(frames,visible=visible)
        lum=contrast_input(frames,visible)
        g=rt._advance(g,lum)
        neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        visual.append(frames);masks.append(visible);proxies.append(proxy)
        for _ in range(5):
            x[rt.ridx]=proxy
            x=(1-net.alpha)*x+net.alpha*np.tanh(W@x+drive)
        turn=15*np.clip((x[dst[0]]-x[dst[1]])/SCALE,-1,1)
        turns.append(turn);errors.append(angle.copy())
        pending=np.clip(pending+turn,-15,15)
        movement=np.where(abs(pending)<.8,0.,np.sign(pending)*np.maximum(1.,abs(pending)))
        pending-=movement
        angle-=movement
        if t%5==0: print(t,np.round(angle[:6],1),flush=True)
    save_json(out/'trials.json',dict(names=names,base=str(base)))
    np.savez(out/'visual.npz',rgb=visual,mask=masks,proxy=proxies,error=errors,turns=turns)
    print('end',np.round(angle,1),time.strftime('%T'))

if __name__=='__main__':
    rollout(Path(sys.argv[2]),Path(sys.argv[1]))
