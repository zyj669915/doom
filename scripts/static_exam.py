"""Evaluate fixed synapses without loading a training library at inference."""
from neural_static_fit import *
from response_fit import run
from neural_recognition import cases
from background_controls import controls
from hashlib import sha256

def fresh():
    z=load_npz(Path('runs/r28-172/0.npz'))
    for a in (-2,2,-4,4,-10,10,-18,18,-20,20,-26,26):
        i=np.argmin(abs(z['angles']-a))
        assert abs(z['angles'][i]-a)<.1
        yield z['frames'][i],dict(kind='empty',angle=a,enemy=False,brick=True)

def examine(model,out):
    net,rt,dst,raw=init(model)
    tests=[list(cases(False)), list(controls(True)),list(fresh())]
    known=set()
    for d in ['200','220','204','216','neg','focus','sides']:
        for frame in load_npz(Path('runs')/('r33-train-'+d)/'frames.npz')['frames']:
            known.add(sha256(frame.tobytes()).hexdigest())
    rows=[]
    for pairs,folder in zip(tests,['r33-eval','r33-controls','r33-extra']):
        if folder=='r33-extra' and not Path('runs/r33-extra/fixed.npz').exists():
            Path('runs/r33-extra').mkdir(exist_ok=True)
            rgb,m,p=input_series(net,rt,[f for f,r in pairs])
            save_npz(Path('runs/r33-extra/fixed.npz'),rgb=rgb,mask=m,proxy=p)
        data=load_npz(Path('runs')/folder/'fixed.npz')
        rgb,mask=map(np.stack,zip(*(project(net,f,120) for f,_ in pairs)))
        np.testing.assert_array_equal(data['rgb'],rgb)
        np.testing.assert_array_equal(data['mask'],mask)
        turns=np.clip(run(net,rt,dst,data)[0],-1,1)
        for (frame,r),v in zip(pairs,turns.T,strict=True):
            val=float(sum(v.tolist())*15)
            ok=val*np.sign(r['angle'])>=2 if r['enemy'] else abs(val)<=2
            digest=sha256(frame.tobytes()).hexdigest()
            rows.append(dict(**r,turns=v.tolist(),yaw=val,passed=bool(ok),shared=digest in known,digest=digest))
    check(model)
    scores=[]
    for block in [rows[:34],rows[34:40],rows[40:70],rows[70:],[r for r in rows if not r['shared']]]:
        scores.append([sum(r['passed'] for r in block),len(block)])
    print(str(model),scores,flush=True)
    print([(r['kind'],r['angle'],round(r['yaw'],2)) for r in rows if not r['passed']],flush=True)
    save_json(out,dict(scores=scores,rows=rows,model=str(model),sha256=sha256(model.read_bytes()).hexdigest()))

if __name__=='__main__':
    for m in sys.argv[1:]:
        p=Path(m)
        examine(p,p.parent/(p.stem+'-exam.json'))
