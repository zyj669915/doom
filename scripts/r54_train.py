from r54_env import *
from r49_fit import checked,replay
from scipy.optimize import minimize
def waitfile(p):
    for i in range(720):
        if p.exists():
            time.sleep(.3);return
        time.sleep(2)
    raise TimeoutError(p)
def main():
    m=Fast(P,EDGE)
    xs=[];ys=[];ts=[]
    for i in [0,2,4,6,7,8,9,10,12,14,16,18,21,23]:
        f=Q/'roll'/f'{i}.npz'
        waitfile(f)
        z=np.load(f);p=Q/f'cache{i}.npz'
        if not p.exists():
            r=record(m,*encode(m,z['frames']))
            np.savez(p,**r)
        r=np.load(p)
        y=r['y'].sum(0)
        np.testing.assert_allclose(y,z['out'],atol=2e-5)
        xs.append(r['j'].sum(0));ys.append(y);ts.append(z['err'])
        print('cached',i,time.strftime('%H:%M:%S'),flush=True)
    x=np.vstack(xs).astype(float);y=np.hstack(ys);e=np.hstack(ts)
    t=np.where(abs(e)>1.35,np.sign(e)*1.55,0.)
    def solve(target):
        def fn(u):
            residual=y+x@u-target
            return .5*(residual@residual+1.2*(u@u)),x.T@residual+1.2*u
        return np.log1p(minimize(fn,np.zeros(m.E),jac=True,method='L-BFGS-B',bounds=[(-.35,.45)]*m.E,options={'maxiter':250}).x).astype('f')
    for name,target in [('sup',t),('labelperm',np.random.default_rng(541).permutation(t))]:
        print(name,checked(m,P,Q/(name+'.npz'),solve(target)),flush=True)
    (Q/'trained.txt').write_text(time.ctime())
if __name__=='__main__':main()
