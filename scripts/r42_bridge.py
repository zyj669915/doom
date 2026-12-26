"""Paired transfer audit. Only the named existing edge gains are trainable."""
from r42_cache import *

def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=1,allow_nan=False))
    tmp.replace(p)
def switch(m,s,k):
    p=parent(s,k)
    check(p)
    m.net.W=m.raw.copy()
    apply_checkpoint(m.net,p)
    w=m.net.W
    assert np.array_equal(w.indices,m.raw.indices) and np.array_equal(w.indptr,m.raw.indptr)
    assert np.array_equal(w.data[m.pos],m.orig)
    m.u=np.zeros(m.E,np.float32)
    del m.tp
    m.apply()
    return p
def run(m,c,jac=False):
    v=[];js=[]
    for i in range(0,c[0].shape[1],32):
        ids=np.arange(i,min(i+32,c[0].shape[1]))
        y,j,_=m.calc(c,ids,jac=jac)
        v.append(y)
        if jac:js.append(j.T)
    return np.concatenate(v),np.concatenate(js) if jac else None
def optimize(y,J,t,cls,allowed):
    # exact gradient at the parent, 96 local updates, nonlinear validation outside.
    u=np.zeros(J.shape[1]);a=0.;b=0.
    wt=np.array([1/(4*sum(cls==q)) for q in cls])
    for i in range(1,97):
        g=np.exp(u)
        grad=(J.T@(wt*(t-y-J@(g-1))))*g
        a=.9*a+.1*grad;b=.999*b+.001*grad**2
        du=.03*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-12)
        u=np.clip(u+np.clip(du,-.03,.03)*allowed,np.log(.04),np.log(6.))
    return u.astype('f')
def write_model(m,p,folder,tag,u):
    path=folder/(tag+'.npz')
    m.u=u;m.apply()
    overlap,_=save_model_npz(m,p,path)
    assert not overlap
    w=m.raw.copy()
    class View:pass
    tmp=View();tmp.W=w
    apply_checkpoint(tmp,path)
    np.testing.assert_allclose(tmp.W.data,m.net.W.data,rtol=2e-6,atol=0)
    assert (tmp.W.data*m.raw.data>0).all()
    before=View();before.W=m.raw.copy();apply_checkpoint(before,p)
    diff=np.flatnonzero(tmp.W.data!=before.W.data)
    assert np.isin(diff,m.pos[u!=0]).all()
    return int(len(diff))
def action(y):return np.where(abs(y)>=.8,np.sign(y),0)
def contrast(y,b,lab):
    a=action(y);c=action(b);t=lab['action'].astype(int)-1
    return dict(changed=int(sum(a!=c)),net_correct=int(sum(a==t)-sum(c==t)),max_signal=float(abs(y-b).max()),
                rms=float(np.sqrt(np.mean((y-b)**2))),target_margin=float(np.mean((y-b)*t)))
def main():
    for p,h in json.loads((R/'input.json').read_text()).items():assert sha(Path(p))==h
    doc,(tr,dv)=data(P)
    tc,dc=cache('train'),cache('dev')
    m=Fast(parent(11,'E'),EDGE)
    direct=np.isin(m.src,np.load(ROOT/'dan-11/edges.npz')['target'])
    assert sum(direct)==61 and m.E==495 and np.all(m.g0==1)
    full=np.ones(m.E,bool)
    for s in seeds:
        folder=R/f'seed{s}';folder.mkdir(exist_ok=True)
        if (folder/'summary.json').exists():continue
        p=switch(m,s,'E')
        jfile=folder/'train_jac.npz'
        if not jfile.exists():
            y,J=run(m,tc,True)
            np.savez(jfile,y=y,J=J)
        else:
            z=np.load(jfile);y=z['y'];J=z['J']
        train_labels=tr['action'].astype(int)
        dest=1.45*(train_labels-1)
        rng=np.random.default_rng(s)
        perm=rng.permutation(len(dest))
        gains={'frozen':np.zeros(495,'f')}
        for tag,mask in [('all495',full),('permuted',full),('subset61',direct),('other434',~direct)]:
            q=perm if tag=='permuted' else np.arange(len(dest))
            gains[tag]=optimize(y,J,dest[q],tr['cls'][q],mask)
        report={'seed':s,'train':{},'development':{},'paired':{},'models':{}}
        if s==11:
            vec=np.sign(J[abs(J).sum(1).argmax()]);h=.02
            vals=[]
            for sign in [1,-1]:
                m.u=sign*h*vec;m.apply();vals.append(run(m,tc)[0])
            fd=(vals[0]-vals[1])/(2*h)
            report['gradient_relerr']=float(np.linalg.norm(fd-J@vec)/np.linalg.norm(J@vec))
            print('gradient',report['gradient_relerr'],flush=True)
            assert report['gradient_relerr']<.05
        for k in arms:
            p=switch(m,s,k)
            for name,u in gains.items():
                tag=k+'_'+name
                n=write_model(m,p,folder,tag,u)
                report['models'][tag]=dict(changed=n,min=float(m.gain().min()),max=float(m.gain().max()))
                if k=='E':
                    yt=y if name=='frozen' else run(m,tc)[0]
                    report['train'][name]=metrics(yt,tr)
                    report['train'][name]['linearization_max_error']=float(abs(yt-y-J@np.expm1(u)).max())
                ydev=run(m,dc)[0]
                if name=='frozen':
                    np.testing.assert_allclose(ydev,np.load(p.parent/'output6.npy'),atol=.00001)
                np.save(folder/(tag+'.npy'),ydev)
                rec=metrics(ydev,dv)
                report['development'][tag]=rec
                if k!='E':
                    report['paired'][tag]=contrast(np.load(folder/('E_'+name+'.npy')),ydev,dv)
                save(folder/'progress.json',report)
                print(s,tag,rec['direction']['hit'],rec['effective']['hit'],rec['empty_turn']['hit'],rec['center_turn']['hit'],time.strftime('%T'),flush=True)
        save(folder/'summary.json',report)
if __name__=='__main__':main()
