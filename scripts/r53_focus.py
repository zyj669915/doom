from r53_margin import *
def focus(x,y,t,tag):
    s=np.nan_to_num(t);side=abs(s)>5;near=side&(abs(s)<9)
    goal=np.sign(s)*np.where(side,np.where(near,1.65,1.85),0)
    w=np.where(side,np.where(near,1.4,1.),np.where(s==0,5.,1.))
    w[-640:]=2.0
    if tag=='focus':w[128:1024]*=.35
    if tag=='steady':
        w[-640:]=3.5
        w[128:1024]*=.5
        w[side&~near]*=1.3
    def fn(v):
        z=x@v+y
        r=z-goal
        return .5*(w@(r*r)+.025*(v@v)),x.T@(w*r)+.025*v
    v=minimize(fn,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,bounds=[(-.92,4)]*x.shape[1],options={'maxiter':650}).x
    return np.log1p(v).astype('f')
if __name__=='__main__':
    m=Fast(BASE,EDGE)
    x,y,t=all_data()
    zz=[load(i) for i in range(32,36)]
    for tag in ['medium','focus','steady']:
        p=R/(tag+'.npz')
        print(tag,checked(m,BASE,p,focus(x,y,t,tag)),flush=True)
        res=evaluate(m,p,zz);np.save(R/(tag+'_dev.npy'),res);print(tag,stats(res),flush=True)
