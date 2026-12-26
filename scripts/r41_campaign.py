"""Reproducible matched S1a campaign. Run one worker; resumable after each batch."""
from r41_fast import *
import os
from r41_dan import feedback

def atomic(p,d):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(p)

def campaign(out,mode,seeds,epochs=6,batches=16,pre=4,danfolder=None):
    path=ROOT/'panel'
    doc,(train,dev)=data(path)
    out.mkdir(parents=True,exist_ok=True)
    edgefile=EDGES if not danfolder else danfolder/'edges.npz'
    mapping=None if not danfolder else json.loads((danfolder/'mapping.json').read_text())
    arms=['A','B','C','D','L']+(['E','Eshuffle','Eoff'] if mapping else [])
    cfg=dict(protocol='S1a development only',mode=mode,seeds=seeds,arms=arms,epochs=epochs,batches=batches,
             pre=pre,base=sha(BASE),edges=sha(edgefile),panel=sha(path/'seq.json'),train=sha(path/'train.npz'),
             dev=sha(path/'dev.npz'),lr=.003,code={n:sha(Path('scripts')/n) for n in
             ['r41_campaign.py','r41_fast.py','r41_pilot.py','r41_dan.py','r40_seq_train.py','r40_train.py']})
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==cfg
    else:atomic(out/'config.json',cfg)
    fr=Frames(path,doc,mode)
    model=Fast(BASE,edgefile)
    traincache=model.prepare(fr,train)
    dvcache=model.prepare(fr,dev)
    def evaldev():
        pred=np.concatenate([model.calc(dvcache,np.arange(i,min(i+32,len(dev['cls']))),jac=False)[0]
                             for i in range(0,len(dev['cls']),32)])
        return pred,metrics(pred,dev)
    for seed in seeds:
        pool=Pool(train,np.random.default_rng(seed),8)
        order=np.stack([pool.batch() for _ in range(epochs*batches)])
        for arm in arms:
            folder=out/f'{seed}-{arm}'
            folder.mkdir(exist_ok=True)
            if (folder/'done.json').exists():continue
            if arm in ('A','B'):
                pos=0;u=np.zeros(model.E,'f')
            else:
                pos=pre*batches
                u=np.load(out/f'{seed}-A'/f'u{pre}.npy')
            m=np.zeros_like(u);v=m.copy();base=0.;count=0;elapsed=0.
            state=folder/'resume.npz'
            if state.exists():
                with np.load(state) as z:
                    u,m,v=z['u'],z['m'],z['v']
                    pos,count=int(z['pos']),int(z['count'])
                    base,elapsed=float(z['base']),float(z['elapsed'])
            model.u=u;model.apply()
            # An interrupted evaluation can be re-created from the last full epoch.
            def evaluate(epoch):
                if (folder/f'score{epoch}.json').exists():return
                checkpoint(model,folder/f'epoch{epoch}.npz')
                np.save(folder/f'u{epoch}.npy',model.u)
                pred,rec=evaldev()
                np.save(folder/f'output{epoch}.npy',pred)
                atomic(folder/f'score{epoch}.json',rec)
                print(seed,arm,epoch,rec['direction'],rec['effective'],rec['empty_turn'],flush=True)
            if pos and pos%batches==0 and (arm in ('A','B') or pos>pre*batches):
                evaluate(pos//batches)
            for i in range(pos,len(order)):
                tick=time.perf_counter()
                if i==pre*batches:
                    m.fill(0);v.fill(0);count=0;base=0.
                ids=order[i];assert len(ids)==32
                local=arm in ('L','E','Eshuffle','Eoff')
                y,j,e=model.calc(traincache,ids,jac=not local,trace=local)
                target=train['action'][ids].astype(int)
                pi=policy(y)
                if arm=='A':
                    d=(SLOPES[target]-pi@SLOPES)/TEMP
                else:
                    rng=np.random.default_rng([seed,i,41])
                    action=(rng.random(len(y))[:,None]>pi.cumsum(1)).sum(1)
                    r=reward_of(action,target)
                    adv=r-base
                    base=.95*base+.05*float(r.mean())
                    if arm in ('D','Eshuffle'):adv=rng.permutation(adv)
                    d=(SLOPES[action]-pi@SLOPES)*adv/TEMP
                if arm.startswith('E'):
                    mod=feedback(model,model.last,adv if arm!='Eoff' else np.zeros_like(adv),mapping)
                    if arm=='Eoff':assert np.max(abs(mod))<1e-7
                    g=-(abs(e)*mod).mean(1)
                elif arm=='L':g=(e*adv).mean(1)
                else:g=(j*model.gain()[:,None])@d/len(y)
                # Local signals are tiny. Normalize with a single fixed scale from the first
                # DAN pilot on train only, consistent across the matched MB conditions.
                if mapping and local:g*=17267924.826165415
                count+=1
                m=.9*m+.1*g;v=.999*v+.001*g*g
                change=.003*(m/(1-.9**count))/(np.sqrt(v/(1-.999**count))+1e-8)
                u=np.clip(model.u+np.clip(change,-.03,.03),np.log(LOW/model.g0),np.log(HIGH/model.g0)).astype('f')
                assert np.isfinite(u).all()
                model.u=u;model.apply();elapsed+=time.perf_counter()-tick
                tmp=folder/'next.npz'
                np.savez(tmp,u=u,m=m,v=v,base=base,count=count,pos=i+1,elapsed=elapsed)
                tmp.replace(state)
                progress=dict(seed=seed,arm=arm,batch=i+1,epoch_size=batches,presentations=(i+1)*32,
                              train_seconds=elapsed,update_rms=float(np.sqrt(np.mean(change**2))),time=time.strftime('%F %T'))
                atomic(out/'progress.json',progress)
                print(progress,flush=True)
                if (i+1)%batches==0:evaluate((i+1)//batches)
                if (out/'PAUSE').exists():return
            atomic(folder/'done.json',dict(train_seconds=elapsed,passed=False,reason='development only, insufficient scenes'))
    atomic(out/'done.json',dict(completed=True,passed=False,reason='development only'))
if __name__=='__main__':
    assert __debug__
    benchcheck=json.loads((ROOT/'bench.json').read_text())
    assert max(benchcheck['errors'])<2e-5
    for name,dan in [('turn',None),('mb',ROOT/'dan-11')]:
        dest=ROOT/('campaign-'+name)
        if (dest/'PAUSE').exists():break
        campaign(dest,'seq4',[11,23,47],danfolder=dan)
        if not (dest/'done.json').exists():break
