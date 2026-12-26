"""Freeze intervention, then independently score all arms on stock maps 29-32 once."""
from r38_data import *
from r37_collect import sha
from r37_data import gather
SEEDS=[11,23,47]
def candidates():
    ad=Path('runs/r37/full4/adaptive')
    files={'supervised':R/'hybrid'/'supervised.npz'}
    for i in SEEDS:
        files['reward_'+str(i)]=ad/f'reward_{i}.npz'
        files['hybrid_'+str(i)]=R/'hybrid'/f'hybrid_{i}.npz'
    for k in ['pair_teacher','pair_hybrid']:files[k]=R/'paired'/(k+'.npz')
    return files
def summary(data):
    r={}
    for name in ['supervised','reward','hybrid','pair_teacher','pair_hybrid']:
        keys=[name] if name in data else [name+'_'+str(i) for i in SEEDS]
        r[name]={k:float(np.mean([data[m][k] for m in keys])) for k in ('sign','direct','left_hit','right_hit','false_turn','all_correct')}
    return r
def freeze():
    assert not (R/'frozen.json').exists() and not Path('data/r38/test').exists()
    cfg=read(Path('runs/r37/full4/split.json'))
    assert read(R/'paired/split.json')['dev']==cfg['dev']
    assert set(TEST).isdisjoint(DEV|set(TRAIN))
    models={};saved=None;dev={}
    for k,p in candidates().items():
        check(p)
        z=np.load(p)
        edges=np.stack((z['source'],z['target']),axis=1)
        if saved is None:saved=edges
        assert np.array_equal(saved,edges) and len(edges)==85000
        q=np.load(p.parent/(k+'_outputs.npz'))
        dev[k]=score(cfg['dev'],q['dev'])
        models[k]=dict(path=str(p),sha256=sha(p))
    table=summary(dev)
    best=max(table,key=lambda k:table[k]['all_correct'])
    choice=best if best in models else best+'_11'
    files=[Path('scripts')/n for n in ['r38_capture.py','r38_exam.py','r38_data.py','r37_data.py','r37_brain.py','r37_collect.py','r37_compare.py','r38_hybrid.py','r37_adapt.py']]
    record=dict(arms=models,dev=dev,summary=table,selected=choice,independent_maps=TEST,radius=4,
        inputs={str(p):sha(p) for p in files+[Path('docs/r38-protocol.md')]},time=time.strftime('%F %T'))
    dump(R/'frozen.json',record)
    print('locked',choice,table,flush=True)
def exam():
    assert __debug__
    frozen=read(R/'frozen.json')
    assert not (R/'exam.json').exists()
    for f,h in frozen['inputs'].items():assert sha(Path(f))==h
    root=Path('data/r38/test')
    manifest=read(root/'manifest.json')
    assert manifest['maps']==TEST==frozen['independent_maps']
    assert manifest['wad']==read(Path('data/r37/manifest.json'))['wad']
    assert len(list(root.glob('m??-r?.json')))==len(TEST)*10
    seen=set(r['hash'] for r in gather(range(4)))
    seen.update(r['hash'] for r in signals(TRAIN,Path('data/r38/train')))
    total=list(signals(TEST,root));clean=[r for r in total if r['hash'] not in seen]
    rows=select(clean,29,32,60,18)
    counts={m:dict(collections.Counter(x['kind'] for x in clean if x['map']==m)) for m in TEST}
    dump(R/'exam_split.json',dict(counts=counts,overlap=len(total)-len(clean),rows=rows))
    print('available',counts,'selected',len(rows),flush=True)
    if not rows:
        dump(R/'exam.json',dict(passed=False,reason='no balanced sample'));return
    model=setup();x=inputs(model,rows,4)
    maps=np.array([r['map'] for r in rows])
    t=targets(rows)-1
    scores={};details={}
    for k,a in frozen['arms'].items():
        p=Path(a['path'])
        assert sha(p)==a['sha256']
        set_model(model,p)
        y=batch_forward(model,x)
        np.save(R/('test_'+k+'.npy'),y)
        scores[k]=score(rows,y)
        val=y.clip(-15,15).sum(0)
        details[k]={}
        for m in TEST:
            mon=(maps==m)&(t!=0);emp=(maps==m)&(t==0)
            details[k][m]=dict(enemy=int(sum(mon)),empty=int(sum(emp)),sign=int(sum(t[mon]*val[mon]>0)),
                effective=int(sum(t[mon]*val[mon]>=.8)),false_turn=int(sum(abs(val[emp])>=.8)))
        print(k,scores[k],time.strftime('%T'),flush=True)
    winner=frozen['selected']
    enough=len(rows)>=60 and len(set(maps[t!=0]))>=2
    passed=bool(enough and scores[winner]['gate'] and frozen['dev'][winner]['gate'])
    result=dict(selected=winner,passed=passed,adequate=enough,individual=scores,
                maps=details,summary=summary(scores),manifest=sha(R/'frozen.json'))
    dump(R/'exam.json',result)
if __name__=='__main__':{'freeze':freeze,'exam':exam}[sys.argv[1]]()
