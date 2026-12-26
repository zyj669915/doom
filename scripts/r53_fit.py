from r53_data import *
from r52_fit import checked,stats,apply_checkpoint,replay,SimpleNamespace
from scipy.optimize import minimize
def load(i):
    with np.load(R/f'b{i}.npz') as z:return dict(z)
def matrices(n):
    xs=[];ys=[];ts=[]
    for i in range(n+4):
        z=load(i) if i<n else dict(np.load(D/f'white/b{i-n}.npz'))
        xs.append(z['j'].sum(0));ys.append(z['y'].sum(0))
        ts.append(z.get('x',np.tile([60,-60,0,np.nan],8)))
    return np.vstack(xs).astype(float),np.hstack(ys).astype(float),np.hstack(ts)
def fit(x,y,t,stop=3,reg=.009,shuffle=False):
    s=np.nan_to_num(t);side=abs(s)>5
    goal=np.where(side,np.sign(s)*1.7,0)
    if shuffle:goal*=np.repeat(np.random.default_rng(53).permutation(np.tile([1,-1],len(t)//8)),4)
    w=np.where(side,1.,stop)
    def objective(v):
        r=x@v+y-goal
        return (np.dot(w,r*r)+reg*(v@v))*.5,x.T@(w*r)+reg*v
    v=minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,bounds=[(-.92,4.)]*x.shape[1],options={'maxiter':450}).x
    print('training approximation',stats(y+x@v),flush=True)
    return np.log1p(v).astype('f')
def setbrain(m,p):
    obj=SimpleNamespace(W=m.raw.copy());apply_checkpoint(obj,p)
    m.net.W.data[:]=obj.W.data
def evaluate(m,p,zz):
    setbrain(m,p)
    return np.hstack([replay(m,(z['a'],z['b'],z['mask'])).sum(0) for z in zz])
def main():
    while not (R/'b31.npz').exists():time.sleep(4)
    m=Fast(BASE,EDGE)
    x,y,t=matrices(32)
    arms={'sup':{},'equal':dict(stop=1.),'shuffle':dict(shuffle=True)}
    for k,kw in arms.items():
        u=fit(x,y,t,**kw)
        audit=checked(m,BASE,R/(k+'.npz'),u)
        print(k,audit,flush=True)
    while not (R/'b35.npz').exists():time.sleep(4)
    zz=[load(i) for i in range(32,36)]
    out={}
    for k,p in [('sup',R/'sup.npz'),('r52',D/'white/sup.npz'),('equal',R/'equal.npz'),('shuffle',R/'shuffle.npz')]:
        f=R/(k+'_dev.npy')
        res=evaluate(m,p,zz)
        np.save(f,res)
        out[k]=stats(res);print(k,out[k],flush=True)
        (R/'metrics.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
