from r49_fit import *
from r50_scene import D
from static_enemy import ColourConnectome,StaticTurnRuntime,apply_checkpoint
from r37_data import sensor,retina
import hashlib
scene=json.loads((D/'scenes.json').read_text())
n=ColourConnectome();raw=n.W.copy()
M,mask=sensor(n.directions,4)
rgb=np.load(D/'frames.npy')
assert [hashlib.sha256(a).hexdigest() for a in rgb]==sum([s['hashes'] for s in scene],[])
out={}
for tag,p in [('unit',D/'unit.npz'),('sup',PARENT)]:
    n.W=raw.copy();check(p);apply_checkpoint(n,p)
    rt=StaticTurnRuntime(n,SCALE)
    y=np.zeros(len(rgb))
    for i in np.random.default_rng(507).permutation(len(rgb)):
        rt.reset()
        x=retina(M,mask,rgb[i])
        y[i]=sum(15*rt.step(x,mask)['turn'] for _ in range(4))
    v=np.array(json.loads((D/('holdout.json' if tag=='unit' else 'compare.json')).read_text())[tag]['y']).ravel()
    err=float(abs(y-v).max())
    assert err<1e-5
    out[tag]=dict(y=y.tolist(),err=err,order=int(sum(y[::2]>y[1::2])))
    print(tag,err,out[tag]['order'],flush=True)
save(D/'replay.json',out)
