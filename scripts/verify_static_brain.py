"""Verify actual fixed-runtime responses from raw RGB, never using training examples for decisions."""
from static_exam import *
from static_enemy import features
from scipy.sparse import coo_matrix

def verify(path,out):
    if not __debug__: raise RuntimeError('enable assertions')
    net,rt,dst,raw=init(path)
    check(path)
    W=net.W
    assert np.array_equal(W.indices,raw.indices) and np.array_equal(W.indptr,raw.indptr)
    assert np.all(np.sign(W.data)==np.sign(raw.data))
    imgs=[]
    rows=[]
    for batch in (list(cases(False)),list(controls(True)),list(fresh())):
        frames=[f for f,_ in batch]
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in frames)))
        hist=features(net,rt,dst,coo_matrix((2,len(raw.indptr)-1)),rgb,mask,7)
        output=np.clip(np.stack([x[0] for x in hist]),-1,1)
        for i in (0,len(batch)-1):
            rt.reset()
            np.testing.assert_allclose(output[:,i],[rt.step(rgb[i],mask[i])['turn'] for _ in range(7)],atol=1e-6)
        for (f,label),actions in zip(batch,output.T,strict=True):
            yaw=15*sum(actions.tolist())
            passed=yaw*np.sign(label['angle'])>=2 if label['enemy'] else abs(yaw)<=2
            rows.append(dict(**label,digest=sha256(f.tobytes()).hexdigest(),yaw=yaw,turns=actions.tolist(),passed=bool(passed)))
            imgs.append(f)
        print('checked',len(rows),flush=True)
    check(path)
    assert len(rows)==82
    assert len(set(r['kind'] for r in rows if r['enemy']))==17
    # Compute overlap only after the model produces all actions.
    seen=set()
    rays=set()
    for d in ['200','220','204','216','neg','sides','focus','near','props','room','walls','cyan']:
        folder=Path('runs')/('r33-train-'+d)
        keep=read_json(Path('runs/r33-j/cyan-training.json'))['selected'] if d=='cyan' else slice(None)
        for f in load_npz(folder/'frames.npz')['frames'][keep]:
            seen.add(sha256(f.tobytes()).hexdigest())
        for rgb in load_npz(folder/'fixed.npz')['rgb'][keep]:
            rays.add(sha256(rgb.tobytes()).hexdigest())
    for r,f in zip(rows,imgs,strict=True):
        r['shared']=r['digest'] in seen
        r['shared_projection']=sha256(project(net,f,120)[0].tobytes()).hexdigest() in rays
    print('overlap',sum(r['shared'] for r in rows),sum(r['shared_projection'] for r in rows))
    assert not any(r['shared'] for r in rows if r['kind']!='empty')
    assert not any(r['shared'] for r in rows[70:])
    ok=all(r['passed'] for r in rows)
    out.mkdir(exist_ok=False)
    save_json(out/'exam.json',dict(passed=ok,model=str(path),hash=sha256(path.read_bytes()).hexdigest(),
        edges=int(np.count_nonzero(raw.data!=W.data)),rows=rows))
    print(sum(r['passed'] for r in rows),len(rows))
    if ok: save_npz(out/'sources.npz',frames=imgs)

if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
