"""All appearance-based features computed on unaltered RGB. Metadata only selects examples."""
from r37_adapt import *
from r37_data import describe,sensor,retina
import hashlib
from r38_capture import TRAIN,TEST
R=Path('runs/r38')
def signals(m,path):
    seen=set()
    for p in sorted(path.glob('m??-r?.json')):
        for i,z in enumerate(read(p)):
            assert z['map'] in m and z['fov']==90
            if z['hash'] in seen:continue
            seen.add(z['hash'])
            d=describe(z)
            actor=max(z['objects'],key=lambda x:x['area'])['id'] if z['objects'] else None
            yield dict(**d,source=str(p.with_suffix('.npz')),index=i,actor=actor,
                       **{k:z[k] for k in ('hash','map','route','t')})

def balanced_pairs():
    assert Path('data/r38/train/manifest.json').exists()
    rows=list(signals(TRAIN,Path('data/r38/train')))
    rows.extend(r for r in signals(range(1,21),Path('data/r37')) if r['map'] not in DEV)
    buckets=collections.defaultdict(lambda:collections.defaultdict(list)); seen=set();empty=[]
    for r in rows:
        if r['hash'] in seen:continue
        seen.add(r['hash'])
        if r['kind']=='empty':empty.append(r)
        if r['kind'] in ['left','right']:buckets[(r['source'],r['actor'],r['name'])][r['kind']].append(r)
    pairs=[]
    for (source,actor,name),b in buckets.items():
        if len(b)!=2:continue
        def cost(ab):
            l,r=ab
            return abs(l['bearing']+r['bearing'])+6*abs(np.log(l['area']/r['area']))+.02*abs(l['t']-r['t'])
        options=[(l,r) for l in b['left'] for r in b['right']]
        pairs.append(min(options,key=cost))
    rng=np.random.default_rng(381)
    rng.shuffle(pairs);rng.shuffle(empty)
    pairs=pairs[:100];chosen=[]
    for l,r in pairs:
        # Prefer an unoccupied view in the same episode when available.
        e=min(empty,key=lambda a:(l['source']!=a['source'],l['map']!=a['map'],abs(l['t']-a['t'])))
        empty.remove(e);chosen.append(e)
    return [l for l,r in pairs]+[r for l,r in pairs]+chosen

def inputs(model,rows,radius):
    net,rt,dst,raw=model
    M,mask=sensor(net.directions,radius)
    rgb=np.empty((len(rows),1771,3),np.float32)
    for src in sorted(set(r['source'] for r in rows)):
        frames=np.load(src)['frames']
        for i,r in enumerate(rows):
            if r['source']==src:
                f=frames[r['index']]
                assert hashlib.sha256(f).hexdigest()==r['hash']
                rgb[i]=retina(M,mask,f)
    vis=np.tile(mask,(len(rows),1));pieces=[]
    for ids in blocks(len(rows)):
        pieces.append(visual(rt,rgb[ids],vis[ids]))
    return dict(rgb=rgb,mask=vis,proxy=np.concatenate(pieces,axis=2))
def score(rows,turn):
    rec=metrics(rows,turn.clip(-15,15).sum(0))
    rec['gate']=rec['sign']>=.95 and rec['false_turn']<=.05
    return rec
def set_model(model,path):
    net,rt,dst,raw=model
    check(path);net.W=raw.copy();apply_checkpoint(net,path)
    assert np.array_equal(net.W.indptr,raw.indptr) and np.array_equal(net.W.indices,raw.indices)
    assert np.all(net.W.data*raw.data>0)
def paired():
    out=R/'paired';out.mkdir(exist_ok=True);assert not (out/"result.json").exists()
    rows=balanced_pairs();n=len(rows)//3
    assert n>=8 and all(r['map'] not in DEV|set(TEST) for r in rows)
    print('pairs',n,collections.Counter(r['map'] for r in rows[:n]),time.strftime('%T'),flush=True)
    base=Path('runs/r37/full4')
    dev=read(base/'split.json')['dev']
    assert not set(r['hash'] for r in rows)&set(r['hash'] for r in dev)
    dump(out/'split.json',dict(train=rows,dev=dev,radius=4))
    valid=dict(np.load(base/'dev.npz'))
    model=setup();net,rt,dst,raw=model
    x=inputs(model,rows,4)
    np.savez(out/'train.npz',**x)
    z=np.load(base/'sensitivity.npz')
    idx=z['idx'];tar=np.repeat(np.arange(net.n,dtype=np.int32),np.diff(raw.indptr))
    set_model(model,base/'adaptive/calibrated.npz')
    gain=np.load(base/'adaptive/calibrated.npz')['gain'].copy()
    target=targets(rows);slopes=np.array([-1.,0.,1.])
    rng=np.random.default_rng(11)
    result={}
    # Main loss on absolute response, plus contrast for the same actor across left and right.
    for i in range(4):
        t,A=refresh(model,x,idx,tar); y=t.sum(0)
        pi=softmax((y[:,None]*slopes+np.array([0.,.8,0.]))/1.2,axis=1)
        if i<3:
            drive=np.clip((target-1)*1.7-y,-1.8,1.8)
            diff=np.maximum(0.,2.6-(y[:n]-y[n:2*n]))
            jac=np.concatenate([A,A[:n]-A[n:2*n]])
            d=fit(jac,np.r_[drive,diff],np.r_[np.ones(len(y)),np.full(n,2.)],gain,.02,.13,150)
        else:
            choice=(rng.random(len(y))[:,None]>pi.cumsum(1)).sum(1)
            drive=(slopes[choice]-pi@slopes)*((choice==target).astype(float)-1/3)/1.2
            d=fit(A,drive,np.ones(len(y)),gain,.02,.13,150)
        gain+=.9*d
        net.W.data[idx]=raw.data[idx]*gain
        print(i,'before',score(rows,t)['all_correct'],time.strftime('%T'),flush=True)
        if i>=2:
            name=['pair_teacher','pair_hybrid'][i-2]
            p=out/(name+'.npz')
            save_npz(p,source=z['source'],target=z['target'],original=z['original'],gain=gain)
            set_model(model,p)
            a=batch_forward(model,x);b=batch_forward(model,valid)
            np.savez(out/(name+'_outputs.npz'),train=a,dev=b)
            result[name]=dict(train=score(rows,a),dev=score(dev,b))
            dump(out/'result.json',result)
            print(name,result[name]['dev'],flush=True)
if __name__=='__main__':paired()

