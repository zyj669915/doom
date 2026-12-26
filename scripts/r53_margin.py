from r53_refine import *
def all_data():
    x,y,t=dataset(16)
    for i in range(20):
        with np.load(R/f'neg{i}.npz') as z:
            x=np.vstack([x,z['j']]);y=np.r_[y,z['y']];t=np.r_[t,np.full(32,np.nan)]
    return x,y,t
def robust(x,y,t,margin):
    s=np.nan_to_num(t);side=abs(s)>5;near=side&(abs(s)<9)
    goal=np.sign(s)*np.where(side,np.where(near,1.65,2.2),0)
    w=np.where(side,np.where(near,1.9,1.),np.where(s==0,4.,1.))
    w[-640:]=.45
    def fn(v):
        z=x@v+y
        r=z-goal
        over=np.where(side,np.sign(s)*np.minimum(z*np.sign(s)-1.4,0),np.sign(z)*np.maximum(abs(z)-.35,0))
        return .5*(w@(r*r+margin*over*over)+.018*(v@v)),x.T@(w*(r+margin*over))+.018*v
    v=minimize(fn,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,bounds=[(-.92,4)]*x.shape[1],options={'maxiter':650}).x
    return np.log1p(v).astype('f')
if __name__=='__main__':
    m=Fast(BASE,EDGE)
    x,y,t=all_data()
    zz=[load(i) for i in range(32,36)]
    for tag,h in [('robust',0),('margin',4)]:
        p=R/(tag+'.npz')
        print(tag,checked(m,BASE,p,robust(x,y,t,h)),flush=True)
        res=evaluate(m,p,zz);np.save(R/(tag+'_dev.npy'),res);print(tag,stats(res),flush=True)
