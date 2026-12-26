"""Fit gains on existing synapses; motor scale and game interface remain fixed."""
from aim_grad import *
from scipy.linalg import cholesky

def objective(record,teach):
    y=record['turns'].astype(float)
    error=record['angle'].astype(float)
    actor=record['active'][None,:]
    if teach:
        goal=error-np.vstack([error[1:],error[-1:]])
        goal=np.where(actor,goal,0.)
        w=np.where(actor,np.where(error==0,3.,1.),4.)
        w[:2]*=.12
    else:
        # Supervision only on a recorded trajectory. No position fed back at run time.
        goal=np.where(actor,np.clip(.33*error,-2.,2.),0.)
        goal[abs(error)<.65]=0.
        w=np.where(actor,np.where(abs(error)<1.45,3.,1.),4.)
        w[0:2]*=.05
    if teach:
        w[:,~actor[0]]=40.
        w[:,[10,11,21]]*=3
    else:
        # Teacher clips cover the intended start and all no-target cases.
        w[:,~actor[0]]=.002
        w[(abs(error)<1.25)&actor]=6.
        goal[abs(error)<1.25]=0.
        w[:2]*=.15
        w[:,[10,11,21]]*=2.
    return y,goal,w

def solve(folder,name,reg,limit,mix,passes):
    data=read_json(folder/'source.json')
    z=np.load(folder/'edges.npz')
    idx=z['idx']
    initial=z['current'][idx]
    matrices=[];initials=[];desired=[];wt=[]
    for i,path in enumerate(data['folders']):
        record=np.load(folder/f'out{i}.npz')
        teacher='teacher' in path
        y,target,weight=objective(record,teacher)
        j=np.load(folder/f'jac{i}.npy',mmap_mode='r')
        # Optimize blocks of consecutive actions to account for neural latency.
        n=y.shape[1]
        blocks=([0,2,4,6,8,10,12,15,18,22] if teacher else list(range(0,len(y)+1,2)))
        for a,b in zip(blocks,blocks[1:]):
            matrices.append(j[:,a*n:b*n].reshape(len(idx),b-a,n).mean(1))
            initials.append(y[a:b].mean(0))
            desired.append(target[a:b].mean(0))
            wt.append(weight[a:b].mean(0))
    A=np.concatenate(matrices,axis=1).T.copy()
    del matrices
    y=np.concatenate(initials)
    t=np.concatenate(desired)
    weight=np.concatenate(wt)
    resid=t-y
    low=np.maximum(.05-initial,-limit)
    high=np.minimum(6.-initial,limit)
    print('shape',A.shape,'before',np.sqrt(np.mean(resid**2)),time.strftime('%T'),flush=True)
    D=np.diag(reg/weight)
    # Factor the dual once. The whitening transform is discarded after fitting.
    aa=A.astype(float)
    L=cholesky(aa@aa.T+D,lower=True)
    del aa
    inv=solve_triangular(L,np.eye(len(t)),lower=True)
    P=(inv.astype(np.float32)@A)
    r=inv@resid
    R=inv@D@inv.T
    def fun(u):
        v=u.astype(np.float32)@P
        d=np.clip(v,low,high)
        return .5*u@R@u-u@r+float(np.dot(v-.5*d,d)),R@u-r+P@d
    opt=minimize(fun,np.zeros_like(r),jac=True,method='L-BFGS-B',options=dict(maxiter=passes,ftol=1e-10,maxcor=12))
    u=inv.T@opt.x
    delta=np.clip(u@A,low,high)
    pred=y+A@delta
    print(opt.message,opt.nit,'after',np.mean((t-pred)**2)**.5,'norm',np.linalg.norm(delta),time.strftime('%T'))
    save_json(folder/(name+'.json'),dict(reg=reg,limit=limit,mix=mix,score=float(np.mean((t-pred)**2)**.5),desired=t.tolist(),pred=pred.tolist()))
    current=z['current'].copy()
    current[idx]+=mix*delta
    keep=current!=1.
    assert np.all(current>0)
    save_npz(folder/(name+'.npz'),source=z['source'][keep],target=z['target'][keep],original=z['original'][keep],gain=current[keep])

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('name')
    p.add_argument('--reg',type=float,default=.00008)
    p.add_argument('--limit',type=float,default=.42)
    p.add_argument('--mix',type=float,default=.75)
    p.add_argument('--passes',type=int,default=75)
    a=p.parse_args()
    solve(a.folder,a.name,a.reg,a.limit,a.mix,a.passes)
