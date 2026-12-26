"""Recurrent training on decisions in a previous completed game, with controls and endpoint loss."""
from aim_exact import *
import hashlib
def logged(policy,net):
    names=[];rgb=[];mask=[];proxy=[];error=[];expected=[]
    for name in suite():
        folder=policy/name
        report=read_json(folder/'report.json')
        frames=load_npz(folder/'frames.npz')['frames'][:-1]
        a,b=map(np.stack,zip(*(project(net,f,120.) for f in frames)))
        rgb.append(a);mask.append(b);proxy.append(np.load(folder/'visual_state.npy'))
        names.append(name)
        error.append([r['error'] for r in report['rows'][:-1]])
        expected.append([r['command']*15 for r in report['rows'][:-1]])
    return names,dict(rgb=np.stack(rgb,1),mask=np.stack(mask,1),proxy=np.stack(proxy,2),error=np.array(error).T,
                      active=np.arange(len(names))<34)
def train(out,base,policy,rounds):
    net,rt,dst,raw=init(base)
    if (policy/'visual.npz').exists():
        data=clips(policy);spec=read_json(policy/'trials.json');names=spec['names'];root=Path(spec['dirs'][0])
    else:
        names,data=logged(policy,net);root=policy
    audit=read_json(root/'audit.json')
    assert audit['hash']==hashlib.sha256(base.read_bytes()).hexdigest()
    out.mkdir(exist_ok=False)
    save_json(out/'params.json',dict(base=str(base),names=names,root=str(root)))
    x=data['error'];active=data['active'];n=len(active)
    fail=np.array([not audit['cases'][k]['passed'] for k in names])
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    gain=net.W.data/raw.data
    W=Batch(net.W);wt=Batch(net.W.T.tocsr())
    anchors=np.load('runs/r34-t/jac.npy')
    blocks=[(0,2),(2,5),(5,9),(9,13),(13,17),(17,21),(21,24),(24,27),(27,30),(30,32)]
    log=[]
    for it in range(rounds+1):
        hist=[];slope=[];turn=[]
        h=net.state(n)
        for j in range(32):
            drive=net.drive(data['rgb'][j],visible=data['mask'][j])
            for _ in range(5):
                h[rt.ridx]=data['proxy'][j]
                if it==0:hist.append(h[src[idx]])
                z=np.tanh(W@h+drive)
                if it==0:slope.append(1-z*z)
                h=(1-net.alpha)*h+net.alpha*z
            turn.append((h[dst[0]]-h[dst[1]])*15/SCALE)
        y=np.stack(turn);log.append(y.tolist());save_json(out/'turns.json',log)
        if it==0:
            for b,k in enumerate(names):
                rows=read_json(root/k/'report.json')['rows']
                err=np.max(abs(y[:,b].clip(-15,15)-np.array([r['command']*15 for r in rows[:-1]])))
                assert err<.02,(k,err)
        center=(abs(x)<1.6)&active
        print(it,time.strftime('%T'),'late',np.percentile(abs(y[24:][center[24:]]),[50,90]),
              'start',np.min((np.sign(x[0])*y[:2].mean(0))[active]),
              'drift',np.round(abs(y[:,~active].cumsum(0)).max(0),3),flush=True)
        if it==rounds:break
        if it==0:
            mats=[]
            for a,b in blocks:
                v=np.zeros_like(h);jac=np.zeros_like(hist[0])
                for j in range(5*b-1,max(-1,5*a-24),-1):
                    if j%5==4 and j>=5*a:v[dst]+=np.array([15,-15])[:,None]/SCALE/(b-a)
                    q=v*net.alpha*slope[j]
                    jac+=q[tar[idx]]*hist[j]*raw.data[idx,None]
                    v=(1-net.alpha)*v+wt@q
                    v[rt.ridx]=0
                mats.append(jac.T)
                print('adjoint',a,time.strftime('%T'),flush=True)
            del hist,slope
            A=np.concatenate(mats+[anchors])
        goals=[];weights=[]
        for a,b in blocks:
            avg=y[a:b].mean(0)
            dist=x[a:b].mean(0)
            sign=np.sign(dist)
            close=(abs(dist)<1.6)&(np.max(abs(x[a:b]),axis=0)<2.1)
            lower=np.minimum(1.03,np.maximum(0,(abs(dist)-1.3)*.38))
            if a==0:lower[:]=.51
            goal=sign*np.clip(sign*avg,lower,2.2)
            goal[close|~active]=0.
            w=np.where(fail,.55,.14)
            w[close]=np.where(fail[close],5.,1.8)
            w[~active]=25.
            if a==0:w[active]=np.where((avg*sign)[active]<.2,4.,.4)
            else:w[abs(dist)>16]=.001
            if a>=21:w[close]*=1.8
            goals.append(goal-avg);weights.append(w)
        w0=np.where(np.arange(len(anchors))<302,.35,.12)
        b=np.concatenate(goals+[np.zeros(len(anchors))])
        weight=np.concatenate(weights+[w0])
        delta=fit(A,b,weight,gain[idx],.00065,.075,130)
        gain[idx]+=delta*min(.83,13/np.linalg.norm(delta))
        net.W.data[:]=raw.data*gain
        keep=gain!=1.
        save_npz(out/f'brain{it+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=gain[keep])
if __name__=='__main__':train(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
