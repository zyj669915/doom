"""Internal synapse training on fixed sensory stimuli. Full forward verification."""
from r52_data import *
from r49_fit import checked,replay,apply_checkpoint,SimpleNamespace
from scipy.special import softmax
def optimize(x,y,t,u,steps,mode,seed):
    # Local eligibility: derivative of signed output w.r.t. fractional synaptic gain.
    # Sum action probabilities exactly; permutation breaks reward/action pairing across trials.
    rng=np.random.default_rng(seed)
    slopes=np.array([1.,-1.,0.]); rewards=np.where(t[:,None]==slopes,1.,-.5)
    rewards[t[:,None]*slopes<0]=-1.
    a=b=0.;u=u.copy()
    for i in range(1,steps+1):
        pred=y+x@np.expm1(u)
        if mode=='sup':delta=1.65*t-pred
        else:
            pi=softmax((pred[:,None]*slopes+[0,0,.8])/.45,axis=1)
            advantage=rewards-(pi*rewards).sum(1,keepdims=True)
            if mode=='unpaired':advantage=advantage[rng.permutation(len(t))]
            delta=(pi*advantage*(slopes-(pi@slopes)[:,None])).sum(1)/.45
        g=(x.T@delta)*np.exp(u)/len(y)-.0003*u
        a=.9*a+.1*g;b=.999*b+.001*g*g
        u=np.clip(u+.012*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-9),-1.15,1.15)
    return u
def stats(y):
    z=y.reshape(-1,4);v=z[:,:2]*[1,-1]
    return {k:int(n) for k,n in dict(n=len(z),sign=(v>0).sum(),effective=(v>=.8).sum(),wrong=(v<=-.8).sum(),
        both=(v>=.8).all(1).sum(),left=(v[:,0]>=.8).sum(),right=(v[:,1]>=.8).sum(),
        center=(abs(z[:,2])>=.8).sum(),empty=(abs(z[:,3])>=.8).sum(),all4=((v>=.8).all(1)&(abs(z[:,2:])<.8).all(1)).sum()).items()}
def main(kind):
    d=D/kind
    for _ in range(600):
        if (d/'b3.npz').exists():break
        time.sleep(2)
    def load(i):return dict(np.load(d/f'b{i}.npz'))
    tr=[load(i) for i in range(4)]
    x=np.vstack([z['j'].sum(0) for z in tr]).astype(float)
    y=np.hstack([z['y'].sum(0) for z in tr]).astype(float)
    t=np.tile([1.,-1.,0.,0.],32)
    seed=5201
    def fit(t,u,n,k='sup'):return optimize(x,y,t,u,n,k,seed)
    zero=np.zeros(x.shape[1]);sup=fit(t,zero,240)
    sh=t*np.repeat(np.random.default_rng(seed).permutation(np.tile([1,-1],16)),4)
    arms=dict(sup=sup,shuffle=fit(sh,zero,240),continue_sup=fit(t,sup,80),reward=fit(t,sup,80,'reward'),
              unpaired=fit(t,sup,80,'unpaired'),reward_only=fit(t,zero,320,'reward'))
    m=Fast(BASE,EDGE)
    for name,u in arms.items():
        p=d/(name+'.npz')
        rec=checked(m,BASE,p,u.astype('f'))
        (d/(name+'.audit.json')).write_text(json.dumps(rec))
        print(kind,name,rec,'train proxy',stats(y+x@np.expm1(u)),flush=True)
    for _ in range(600):
        if (d/'b7.npz').exists():break
        time.sleep(2)
    dv=[load(i) for i in range(4,8)]
    def run(name,p,data,tag):
        f=d/(name+'_'+tag+'.npy')
        if f.exists():return np.load(f)
        v=SimpleNamespace(W=m.raw.copy());apply_checkpoint(v,p)
        m.net.W.data[:]=v.W.data
        yy=np.hstack([replay(m,(z['a'],z['b'],z['mask'])).sum(0) for z in data])
        assert np.isfinite(yy).all()
        tmp=f.with_suffix('.part.npy');np.save(tmp,yy);tmp.replace(f)
        return yy
    out={}
    for name,p in [('base',BASE)]+[(k,d/(k+'.npz')) for k in arms]+[('r48',PARENT)]:
        yy=run(name,p,dv,'dev')
        if name=='base':np.testing.assert_allclose(yy,np.hstack([z['y'].sum(0) for z in dv]),atol=2e-5)
        out[name]=stats(yy)
        tmp=d/'metrics.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(d/'metrics.json')
        print(kind,name,'DEV',out[name],time.strftime('%H:%M:%S'),flush=True)
    for k in ['sup','reward']:
        print(kind,k,'TRAIN',stats(run(k,d/(k+'.npz'),tr,'train')),flush=True)
    (d/'done.txt').write_text(time.ctime())
if __name__=='__main__':main(sys.argv[1])
