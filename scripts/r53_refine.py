from r53_fit import *
def dataset(n):
    x,y,t=matrices(32)
    for name,num in [('m',32),('n',n)]:
        for i in range(num):
            with np.load(R/f'{name}{i}.npz') as z:
                x=np.vstack([x,z['j'].sum(0)])
                y=np.r_[y,z['y'].sum(0)]
                t=np.r_[t,z['x']]
    return x,y,t
def solve(x,y,t,near=1.,shuf=False):
    s=np.nan_to_num(t);side=abs(s)>5
    goal=np.sign(s)*np.where(side,np.where(abs(s)<9,1.65,1.85),0)
    if shuf:goal*=np.repeat(np.random.default_rng(533).permutation(np.tile([1,-1],len(t)//4)),2)
    w=np.where(side,np.where(abs(s)<9,near,1.),np.where(s==0,5.,1.))
    def fn(v):
        r=x@v+y-goal
        return .5*(np.dot(w,r*r)+.025*(v@v)),x.T@(w*r)+.025*v
    v=minimize(fn,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,bounds=[(-.92,4.)]*x.shape[1],options={'maxiter':600}).x
    return np.log1p(v).astype('f')
def main():
    while not (R/'n15.npz').exists() or not (R/'m31.npz').exists():time.sleep(3)
    x,y,t=dataset(16)
    m=Fast(BASE,EDGE)
    zz=[load(i) for i in range(32,36)]
    for k,w,sh in [('near',2.,False),('no_near',0.,False),('random',2.,True)]:
        u=solve(x,y,t,w,sh)
        p=R/(k+'.npz')
        print(k,checked(m,BASE,p,u),flush=True)
        res=evaluate(m,p,zz)
        np.save(R/(k+'_dev.npy'),res)
        print(k,stats(res),flush=True)
if __name__=='__main__':main()
