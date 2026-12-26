"""Conservative repeated linearization for real misses, center and matched controls."""
from aim_exact import *

def train(out,base,rounds,extra):
    out.mkdir(exist_ok=False)
    model=init(base);net,rt,dst,raw=model
    data,names,x=readsets([Path('runs/r34-center-data'),*extra,Path('runs/r34-flanks')])
    # Remove identical observations, choose the representative center from the fine sweeps.
    active=np.array([n in ROSTER.values() for n in names])
    groups0={}
    for i,rgb in enumerate(np.concatenate([a['rgb'] for a in data])):
        if active[i] and (i<len(names)-544 or i>=len(names)-544 and (abs(x[i]) in [3,5,9,12,15] or
                (x[i]>0 and names[i] in ['LostSoul','Spectre','Revenant','Zombieman','ShotgunGuy','Archvile']))):
            groups0.setdefault(rgb.tobytes(),i)
    ids=np.array(sorted(groups0.values()))
    merged={k:np.concatenate([z[k] for z in data],axis=-1 if k=='proxy' else 0) for k in data[0]}
    data=[{k:(a[:,b] if k=='proxy' else a[b]) for k,a in merged.items()} for b in np.array_split(ids,(len(ids)+63)//64)]
    del merged
    names=np.array(names)[ids].tolist();x=x[ids]
    center=abs(x)<1.43;flank=abs(x)>2.
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    t=negative();h=None;log=[]
    save_json(out/'params.json',dict(base=str(base),labels=list(zip(names,x.tolist()))))
    print('views',len(names),time.strftime('%T'),flush=True)
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,26 if i==0 else 15)
        onset,dv,history=forward(net,rt,dst,t,np.arange(net.n))
        r=y*np.sign(x)
        low=np.minimum(1.05,np.maximum(0,(abs(x)-1.32)*.42))
        high=np.minimum(2.3,np.maximum(.04,(abs(x)-1.26)*.76))
        target=np.sign(x)*np.clip(r,low,high)
        target[center]=0
        controls=onset[7:].mean(0)
        print('score',i,np.round(np.percentile(abs(y[center]),[50,90,100]),4),'wrong',sum(flank&(r<0)),
            'weak',sum(flank&(r<.3)),'approach',np.round(np.percentile(r[abs(x)>5],[0,10,50]),2),
            'ctrl',np.round(controls,3),flush=True)
        log.append(dict(turn=y.tolist(),controls=onset.tolist()))
        save_json(out/'iterations.json',log)
        if i==rounds:break
        if i%3==0:
            jac=exact(net,rt,dst,raw,idx,tar,h)
            np.save(out/'jac.npy',jac)
        end=exact(net,rt,dst,raw,idx,tar,[history[-1]])
        A=np.concatenate([jac,end])
        goal=np.r_[target-y,-controls]
        w=np.where(r<low,1.,.1)
        w[(r<.08)&flank]=2.
        w[center]=[12,25,50,105,180,260][min(i,5)]
        w=np.r_[w,np.full(6,120.)]
        delta=fit(A,goal,w,current[idx],.00085,.092,100)
        rate=min(.89,[20.,17.,13.,10.,7.,5.][min(i,5)]/np.linalg.norm(delta))
        print('step',rate,'pred',np.median(abs((y+jac@delta*rate)[center])),time.strftime('%T'),flush=True)
        current[idx]+=rate*delta
        net.W.data[:]=raw.data*current
        keep=current!=1.
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])
if __name__=='__main__':train(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),list(map(Path,sys.argv[4:])))
