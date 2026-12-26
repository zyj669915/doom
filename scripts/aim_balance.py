"""Train the sign and angular profile of the existing DNa02 pathway using equilibrium responses."""
from brake_fit import *
def run(out,base,rounds,dirs):
    out.mkdir(exist_ok=False)
    model=init(base)
    net,rt,dst,raw=model
    assert np.array_equal(net.W.indices,raw.indices)
    data,names,x=readsets(dirs)
    neg=np.array([n not in ROSTER.values() for n in names])
    center=(abs(x)<1.18)&~neg
    flank=(abs(x)>2)&~neg
    target=np.where(neg,0,np.sign(x)*np.minimum(1.6,np.maximum(0.,(abs(x)-1.22)*.32)))
    save_json(out/'config.json',dict(base=str(base),labels=list(zip(names,x.tolist())),goal=target.tolist()))
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    gain=net.W.data/raw.data
    # Learn a common multiplicative gain on the existing DNa02 inputs. Fixed decoder.
    direct=np.isin(tar,dst)
    h=None;log=[]
    for i in range(rounds+1):
        y,h,deriv=steady(model,data,h,19 if i==0 else 11)
        response=np.sign(x)*y
        print(i,len(y),time.strftime('%T'),'center',np.round(np.percentile(abs(y[center]),[50,90,100]),3),
              'wrong',sum(response[flank]<0),'slow',sum(response[flank]<.3),
              'control',np.round(y[neg],3),flush=True)
        log.append(y.tolist());save_json(out/'training.json',log)
        if i==rounds:break
        if i==0:
            mult=np.clip((y[flank]@target[flank])/(y[flank]@y[flank]),1.,2.6)
            print("motor synapse multiplier",mult,flush=True)
            gain[direct]*=mult
            net.W.data[:]=raw.data*gain
            continue
        e=adjoint(net,rt,dst,deriv).sum(1)
        var=np.mean([np.std(z,axis=1) for z in h],axis=0)
        strength=np.abs(e[tar]*raw.data)*var[src]
        strength[direct]=0.
        idx=np.argpartition(-strength,85000)[:85000]
        jac=np.ascontiguousarray(np.concatenate([z[src[idx]].T for z in h])*(e[tar[idx]]*raw.data[idx]),dtype=np.float32)
        # Hinge on response magnitude beyond 2 degrees, stronger centering later.
        desired=np.where(flank,np.sign(x)*np.clip(response,abs(target)*.76,abs(target)*1.27),target)
        desired=np.where(center,0.,desired)
        weight=np.where(neg,120.,np.where(center,14.,1.))
        weight[flank&(response>abs(target)*.76)]=.14
        weight[flank&(response<.2)]*=3.
        reg=.00011
        d=fit(jac,desired-y,weight,gain[idx],reg,.22,110)
        before=y+jac@d
        np.savez(out/'calib.npz',idx=idx,jac=jac,y=y,initial=gain)
        print('predicted',np.mean(abs(before[center])),np.sum(before[flank]*np.sign(x[flank])<0),np.linalg.norm(d),flush=True)
        gain[idx]+=.74*d
        net.W.data[:]=raw.data*gain
        keep=gain!=1
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),list(map(Path,sys.argv[4:])))
