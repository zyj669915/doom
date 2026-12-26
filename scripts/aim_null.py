"""Small trust region correction using the actual recurrent residuals as training labels."""
from aim_exact import *

def run(out,base,rounds):
    out.mkdir(exist_ok=False)
    net,rt,dst,raw=init(base)
    idx=np.load('runs/r34-f/calib.npz')['idx']
    src=raw.indices;tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    current=net.W.data/raw.data
    selected,local=np.unique(src[idx],return_inverse=True)
    t=negative()
    log=[]
    save_json(out/'params.json',dict(base=str(base)))
    anchors=np.load('runs/r34-k/jac.npy')[308::3]
    center=np.load('runs/r34-l/jac4.npy')
    for i in range(rounds+1):
        onset,dv,history=forward(net,rt,dst,t,selected)
        total=onset.cumsum(0)
        drift=total[-1]+14*onset[-1]
        print(i,'peak',np.round(abs(total).max(0),3),'forecast',np.round(drift,3),flush=True)
        log.append(dict(controls=onset.tolist(),forecast=drift.tolist()))
        save_json(out/'iterations.json',log)
        if i==rounds or (np.max(abs(total))<.48 and np.max(abs(drift))<.38):break
        e=adjoint(net,rt,dst,dv)[tar[idx]]*raw.data[idx,None]
        j=response_jac(np.stack(history),local,e).T.reshape(18,6,-1)
        blocks=[(0,3),(3,8),(8,18)]
        controls=np.concatenate([onset[a:b].mean(0) for a,b in blocks])
        A=np.concatenate([center,anchors]+[j[a:b].mean(0) for a,b in blocks])
        goal=np.r_[np.zeros(len(center)+len(anchors)),-controls]
        weight=np.r_[np.full(len(center),2.),np.full(len(anchors),.12),np.repeat([.2,2.,9.],6)]
        free=(current[idx]>.55)&(current[idx]<5.49)
        aa=A[:,free].astype(float)
        d=aa.T@np.linalg.solve(aa@aa.T+np.diag(.00025/weight),goal)
        print('norm',np.linalg.norm(d),max(abs(d)),flush=True)
        current[idx[free]]+=d*min(.96,.48/max(abs(d)))
        net.W.data[:]=raw.data*current
        keep=current!=1
        save_npz(out/f'brain{i+1}.npz',source=src[keep],target=tar[keep],original=raw.data[keep],gain=current[keep])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

