"""Additional seed-11 positive control, training labels only. No tuning on dev."""
from r43_train import *
def main():
    f=OUT/'11'
    p=R/'seed11/Eoff_subset61.npz'
    m=Fast(p,ED)
    _,(tr,dv)=data(P)
    tc=cache('train')
    y,j=run(m,tc,True)
    t=1.45*(tr['action'].astype(int)-1)
    # local response as a function of *relative* multiplicative gains
    u=optimize(y,j*m.g0[None,:],t,tr['cls'],np.ones(m.E,bool))
    u=np.clip(u,np.log(.04/m.g0),np.log(5.999995/m.g0))
    n=save_child(m,p,f,'strong_supervision',u)
    yt=run(m,tc)[0]
    yv=run(m,cache('dev'))[0]
    np.save(f/'strong_supervision.npy',yv)
    r=dict(train_before=metrics(y,tr),train_after=metrics(yt,tr),dev=metrics(yv,dv),
           train_move=contrast(yt,y,tr),dev_move=contrast(yv,np.load(f/'off.npy'),dv),
           min_gain=float(m.gain().min()),max_gain=float(m.gain().max()),changed=n)
    save(f/'stress.json',r);print(r)
if __name__=='__main__':main()

