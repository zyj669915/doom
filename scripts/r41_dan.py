"""Anatomically restricted exploratory DAN intervention, never invoked in deployment."""
from r41_pilot import *
from r40_edges import locate
from probe_visual_target import read_graph,DEFAULT_ROOT
from neural_static_fit import ColourConnectome

def connect(folder):
    graph,manifest=read_graph(DEFAULT_ROOT)
    net=ColourConnectome()
    assert np.array_equal(net.body_ids,graph['neuron_body_id'])
    t=np.array(manifest['strings']['type'])[graph['neuron_type']]
    nt=np.array(manifest['strings']['transmitter'])[graph['neuron_nt']]
    kc=np.flatnonzero(t=='KCg-d')
    targets=np.flatnonzero(np.isin(t,['MBON11','MBON27']))
    pos,tar,src,original=locate(net.W,targets,kc)
    mapping=[]
    for i in targets:
        is_reward=t[i]=='MBON27'
        group='PAM01' if is_reward else 'PPL101'
        d=np.intersect1d(net.W[i].indices,np.flatnonzero((t==group)&(nt=='dopamine')))
        assert len(d)
        mapping.append(dict(target=int(i),mbon=t[i],mbon_id=int(net.body_ids[i]),group=group,positive=is_reward,
                            edges=int(sum(tar==i)),dan=d.tolist(),dan_ids=net.body_ids[d].astype(int).tolist()))
    assert len(pos)==407
    np.savez(folder/'edges.npz',pos=pos,target=tar,source=src,original=original)
    (folder/'mapping.json').write_text(json.dumps(mapping,indent=1))
    return mapping

def feedback(model,h,adv,mapping):
    # Post-decision counterfactual pulse with no sensory input. Discard both states.
    w=Batch(model.net.W)
    alpha=model.net.alpha
    pulse=np.zeros_like(h)
    for row in mapping:
        pulse[row['dan']]=.3*np.maximum(0,adv if row['positive'] else -adv)
    both=np.concatenate([h,h],axis=1)
    stim=np.concatenate([pulse,np.zeros_like(pulse)],axis=1)
    b=h.shape[1]
    for _ in range(3):
        both=(1-alpha)*both+alpha*np.tanh(w@both+stim)
    diff=both[:,:b]-both[:,b:]
    mod=np.zeros((model.E,b),'f')
    for row in mapping:
        mod[model.tar==row['target']]=diff[row['dan']].mean(0)
    assert np.isfinite(mod).all()
    return mod
def run(folder,seed):
    folder.mkdir(parents=True,exist_ok=False)
    mapping=connect(folder)
    model=Temporal(BASE,folder/'edges.npz')
    path=ROOT/'panel'
    doc,(tr,dv)=data(path)
    fr=Frames(path,doc,'seq4')
    pool=Pool(tr,np.random.default_rng(seed),8)
    record={'seed':seed,'mapping':mapping,'panel':sha(path/'seq.json'),'scores':{},'steps':[]}
    ids=pool.batch()
    y,j,e=model.forward_frames(*batch(fr,tr,ids),trace=True)
    model.u=step(model,y,j,e,tr['action'][ids],'A')
    model.apply()
    parent=model.u.copy()
    print('supervision complete',flush=True)
    ids=pool.batch()
    y,j,e=model.forward_frames(*batch(fr,tr,ids),trace=True)
    h=model.last.copy()
    label=tr['action'][ids]
    rng=np.random.default_rng(seed)
    act=(rng.random(len(y))[:,None]>policy(y).cumsum(1)).sum(1)
    adv=reward_of(act,label)
    record.update(actions=act.tolist(),reward=adv.tolist(),trace_rms=float(np.sqrt(np.mean(e**2))))
    branches={'off':parent,'A':step(model,y,j,e,label,'A',seed),'C':step(model,y,j,e,label,'C',seed),'L':step(model,y,j,e,label,'L',seed)}
    # Eligibility magnitude marks active synapses. Depression is a model assumption.
    eligibility=np.abs(e)
    scale=None
    for name,feedback_signal in [('zero',np.zeros_like(adv)),('DAN',adv),('shuffled',rng.permutation(adv))]:
        mod=feedback(model,h,feedback_signal,mapping)
        update=-(mod*eligibility).mean(1)
        if name=='zero':
            assert np.max(abs(mod))<1e-7
            continue
        if scale is None:scale=.003/max(float(np.sqrt(np.mean(update**2))),1e-15)
        branches[name]=np.clip(parent+np.clip(scale*update,-.03,.03),np.log(LOW/model.g0),np.log(HIGH/model.g0)).astype('f')
        record['steps'].append(dict(name=name,scale=scale,mean_response=float(mod.mean()),peak=float(np.abs(mod).max())))
    assert np.array_equal(h,model.last)
    print(record['steps'],flush=True)
    for name,u in branches.items():
        model.u=u;model.apply()
        checkpoint(model,folder/(name+'.npz'))
        pred=predict(model,fr,dv,'seq4',block=32)
        np.save(folder/(name+'.npy'),pred)
        rec=metrics(pred,dv)
        rec['changed_from_parent']=int((u!=parent).sum())
        rec['max_delta_y']=float(abs(pred-np.load(folder/'off.npy')).max())
        record['scores'][name]=rec
        (folder/'result.json').write_text(json.dumps(record,indent=1,allow_nan=False))
        print(name,rec['effective'],rec['empty_turn'],rec['max_delta_y'],flush=True)
if __name__=='__main__':run(ROOT/('dan-'+sys.argv[1]),int(sys.argv[1]))
