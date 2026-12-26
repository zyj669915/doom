"""Replay each class with the single-frame runtime. No game data other than RGB."""
from r37_verify import *
def replay():
    root=Path('runs/r38')
    rows=read(root/'exam_split.json')['rows']
    if not rows:return
    lock=read(root/'frozen.json')
    net=ColourConnectome()
    raw=net.W.copy()
    M,ok=sensor(net.directions,lock['radius'])
    result={}
    for name in [lock['selected'],'supervised','hybrid_11']:
        p=Path(lock['arms'][name]['path'])
        check(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==lock['arms'][name]['sha256']
        net.W=raw.copy();apply_checkpoint(net,p)
        rt=StaticTurnRuntime(net,SCALE)
        parallelize(SimpleNamespace(net=net,motor=rt))
        expected=np.load(root/('test_'+name+'.npy'))
        errors={}
        for kind in ('left','right','empty'):
            i=next(i for i,r in enumerate(rows) if r['kind']==kind)
            r=rows[i]
            img=np.load(r['source'])['frames'][r['index']]
            assert hashlib.sha256(img).hexdigest()==r['hash']
            rgb=retina(M,ok,img)
            rt.reset()
            turns=np.array([rt.step(rgb,ok)['turn']*15 for j in range(4)])
            errors[kind]=float(abs(turns-expected[:,i].clip(-15,15)).max())
        print(name,errors,flush=True)
        assert max(errors.values())<.001
        result[name]=errors
    dump(root/'rgb_check.json',result)
if __name__=='__main__':replay()
