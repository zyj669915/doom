"""Calibrate residual neural response to close-range blue uniforms while anchoring other training trials."""
from response_fit import *

def calibrate():
    out=Path('runs/r33-j')
    out.mkdir(exist_ok=False)
    base=Path('runs/r33-i/brain1.npz')
    net,rt,dst,raw=init(base)
    folder=Path('runs/r33-train-cyan')
    data=load_npz(folder/'fixed.npz')
    blocked={x.tobytes() for x in load_npz(Path('runs/r33-controls/fixed.npz'))['rgb']}
    take=np.array([x.tobytes() not in blocked for x in data['rgb']])
    data=dict(rgb=data['rgb'][take],mask=data['mask'][take],proxy=data['proxy'][:,:,take])
    save_json(out/'cyan-training.json',dict(selected=np.flatnonzero(take).tolist()))
    tape=[]
    t,h,deriv=run(net,rt,dst,data,tape)
    y=np.clip(t,-1,1).sum(0)*15.
    print('before',np.round(y,3),flush=True)
    z=np.load('runs/r33-i/tangent.npz')
    idx=z['idx']
    source=raw.indices
    target=np.repeat(np.arange(len(raw.indptr)-1,dtype=np.int32),np.diff(raw.indptr))
    initial=net.W.data/raw.data
    np.testing.assert_allclose(initial,z['current'],atol=1e-5)
    _,terms=sensitivity(net,rt,dst,deriv)
    part=np.zeros((len(idx),len(y)),np.float32)
    for state,term in zip(tape,terms):
        part+=state[source[idx]]*term[target[idx],None]
    new=(part.T*raw.data[idx]).astype(float)
    jac=np.concatenate([z['jac'],new])
    mask=(initial[idx]>.16)&(initial[idx]<3.94)
    jac[:,~mask]=0
    target_change=np.r_[np.zeros(len(z['y'])),-y]
    # Penalize new control responses while leaving existing training outputs unchanged.
    for name,penalty in [('regular',.01),('precise',.001)]:
        a=jac.copy()
        d=np.zeros(len(idx))
        for _ in range(20):
            v=a.T@np.linalg.solve(a@a.T+penalty*np.eye(len(jac)),target_change-jac@d)
            extra=abs(v+d)>.05
            if not np.any(extra):
                d+=v
                break
            d[extra]=.05*np.sign((v+d)[extra])
            a[:,extra]=0
        pred=y+new@d
        print(name,np.linalg.norm(d),np.max(abs(z['jac']@d)),np.round(pred,2),flush=True)
        current=initial.copy()
        current[idx]+=d
        keep=current!=1.
        save_npz(out/(name+'.npz'),target=target[keep],source=source[keep],gain=current[keep],original=raw.data[keep])
        save_json(out/(name+'.json'),dict(base=str(base),penalty=penalty,before=y.tolist(),estimate=pred.tolist()))

if __name__=='__main__': calibrate()
