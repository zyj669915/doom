"""Fit fixed sign scalar gains. Labels used offline only."""
from r48_screen import *
from r44_vision import checked
from r41_dan import feedback
from r43_train import mapping,policy,reward_of,SLOPES,TEMP,metrics
from types import SimpleNamespace
def labels(rows):
    return np.array([int(np.sign(r['bearing'])) if r['cls']=='side' else 0 for r in rows])
def fit(y,J,tr,target,uniform=False):
    # Equal mass for left,right,empty,center. Temper repeated examples by map.
    weight=np.zeros(len(y))
    for k in ['center','empty','left','right']:
        ids=[i for i,r in enumerate(tr) if (r['cls']==k or (k in ['left','right'] and target[i]==(1 if k=='left' else -1)))]
        c=Counter(tr[i]['m'] for i in ids)
        a=np.array([1/np.sqrt(c[tr[i]['m']]) for i in ids])
        weight[ids]=a/a.sum()/4
    if uniform:weight.fill(1/len(y))
    J=J.astype(float)
    u=np.zeros(J.shape[1]);v=w=0
    for step in range(1,97):
        p=y+J@np.expm1(u)
        residual=weight*(1.45*target-p)
        grad=J.T@residual*np.exp(u)-.0001*u
        v=.9*v+.1*grad;w=.999*w+.001*grad*grad
        u+=.03*np.clip((v/(1-.9**step))/(np.sqrt(w/(1-.999**step))+1e-10),-1,1)
        u=np.clip(u,-1.2,1.2)
    return u.astype('f')
def reward(m,u,tr,seed=4803):
    # One prespecified batch, same policy samples and postsynaptic state for controls.
    ids=np.r_[np.arange(16),640:648,672:680]
    rows=[tr[i] for i in ids]
    tc=batchdata(m,rows)
    m.u=u;m.apply()
    y,j,_=m.calc(tc,np.arange(32))
    h=m.last.copy()
    view=SimpleNamespace(net=m.net,E=len(mapping),tar=np.array([r['target'] for r in mapping]))
    pos=np.array([q['positive'] for q in mapping])
    mods=[]
    for v in [1.,-.5,-1.]:
        a=feedback(view,h,np.full(len(y),v),mapping)
        mods.append(a[pos].mean(0)-a[~pos].mean(0))
    assert np.array_equal(m.last,h)
    pi=policy(y)
    rng=np.random.default_rng(seed)
    act=(rng.random((128,len(y),1))>pi.cumsum(1)[None]).sum(2).clip(0,2)
    t=labels(rows)+1
    r=reward_of(act,t[None])
    factor=(SLOPES[act]-pi@SLOPES)/TEMP
    def signal(a):
        return sum(b*((a==v)*factor).mean(0) for b,v in zip(mods,[1.,-.5,-1.]))
    unpaired=rng.permuted(r,axis=0)
    np.savez(F/('reward.npz' if seed==4803 else 'reward%d.npz'%seed),ids=ids,y=y,mods=mods,actions=act,rewards=r,unpaired=unpaired)
    arms={}
    for key,d in [('dan',signal(r)),('scalar',(factor*r).mean(0)),('unpaired',signal(unpaired)),('continue',(SLOPES[t]-pi@SLOPES)/TEMP)]:
        g=(j*m.gain()[:,None])@d
        lo,hi=0.,1.
        g=g/np.sqrt(np.mean(g*g))
        for _ in range(48):
            mid=(lo+hi)/2
            if np.mean(np.clip(mid*g,-.1,.1)**2)<.02**2:lo=mid
            else:hi=mid
        du=np.clip(hi*g,-.1,.1)
        assert abs(np.sqrt(np.mean(du*du))-.02)<1e-6
        arms[key]=(u+du).astype('f')
    return arms
def score(y,rows):
    t=labels(rows)
    a=np.where(abs(y)>=.8,np.sign(y),0)
    s=t!=0
    rec=metrics(y,dict(cls=np.array([('left' if b>0 else 'right') if b else r['cls'] for r,b in zip(rows,t)]),bearing=np.array([r['bearing'] for r in rows])))
    rec.update(wrong=int(sum(s&(a==-t))),correct=int(sum(a==t)),both=int(sum((a[s][::2]==1)&(a[s][1::2]==-1))))
    maps=np.array([r['m'] for r in rows])
    rec['maps']={str(m):[int(sum(b)),int(sum(b&(y*t>0))),int(sum(b&(a==t))),int(sum(b&(a==-t)))] for m in np.unique(maps[s]) for b in [s&(maps==m)]}
    return rec
def main():
    assert all(sha(Path(p))==h for p,h in json.loads((F/'config.json').read_text()).items())
    tr,dv=records('train'),records('dev')
    features=dict(np.load(F/'features.npz'))
    base=[];dev=[]
    for i in range(5):
        z=np.load(F/f'batch/dev{i}.npz')
        base.append(z['y']);dev.append((np.stack([z['a']]*4),z['b'],z['mask']))
    out={'frozen':score(np.concatenate(base),dv)}
    np.save(F/'frozen.npy',np.concatenate(base))
    for family in ['sup','legacy','shuffle','quota']:
        t=labels(tr)
        if family=='shuffle':t[:640]*=np.repeat(features['flip'].astype(int),2)
        u=fit(features['y'],features[family],tr,t)
        m=Fast(BASE,F/(family+'_edges.npz'))
        arms={family:u}
        if family=='sup':arms.update(reward(m,u,tr))
        for tag,v in arms.items():
            model=checked(m,BASE,F/(tag+'.npz'),v)
            assert np.all((m.gain()>=.04)&(m.gain()<=6.))
            y=np.concatenate([m.calc(c,np.arange(32),jac=False)[0] for c in dev])
            np.save(F/(tag+'.npy'),y)
            out[tag]=dict(**score(y,dv),**model)
            save(F/'progress.json',out)
            print(tag,out[tag]['effective'],out[tag]['wrong'],out[tag]['correct'],flush=True)
        del m
    save(F/'done.json',out)
if __name__=='__main__':main()


