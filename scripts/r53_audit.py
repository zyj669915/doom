"""Independent post-hoc verification of raw trials and scoring."""
from pathlib import Path
import json,numpy as np,hashlib,sys
R=Path('runs/r53')
for phase in ('live','exam'):
    d=R/(phase+'_'+sys.argv[1])
    if not (d/'result.json').exists():continue
    r=json.loads((d/'result.json').read_text())
    tr=np.array(r['trace']);ts=r['trials']; assert tr.shape==(19,32)
    yy,xx=np.ogrid[:240,:320]
    commands=[]
    for t in range(19):
        z=np.load(d/(f's{t}.npz' if t<18 else 'last.npz'))
        assert np.array_equal(z['err'],tr[t])
        img=z['raw'].copy()
        for i,(k,q) in enumerate(ts):
            if q is not None and abs(tr[t,i])<45:
                img[i][(xx-159.5+160*np.tan(np.deg2rad(tr[t,i])))**2+(yy-120)**2<=324]=255
        assert np.array_equal(img,z['frames'])
        if t==18:break
        act=z['act'];commands.append(act)
        assert np.array_equal(act,np.where(abs(z['y'])>=.8,-2*np.sign(z['y']),0))
        assert abs(tr[t+1]-tr[t]-act).max()<.01
    good=(abs(tr[-5:])<=2).all(0)&(np.ptp(tr[-5:],axis=0)<.05)
    results=[]
    for i,(k,q) in enumerate(ts):
        ok=bool(good[i] if q else (abs(tr[:,i])<.05).all())
        results.append(dict(map=k,initial=q,final=float(tr[-1,i]),success=ok,actions=int(np.count_nonzero(np.array(commands)[:,i]))))
    print(phase,'misses',[a for a in results if not a['success']])
    assert sum(a['success'] for a in results if a['initial'])==r['side']
    (d/'audit.json').write_text(json.dumps(results,indent=2))
