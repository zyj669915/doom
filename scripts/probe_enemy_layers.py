"""Cross-distance probes, no influence on steering."""
import numpy as np
from static_enemy import (ColourConnectome, StaticTurnRuntime, SCALE, groups, load_npz,
                          save_json, read_json, Path, project, apply_checkpoint)
from probe_static_position import collect


def run(out):
    net=ColourConnectome()
    apply_checkpoint(net,Path('runs/r26-combined/edges.npz'))
    rt=StaticTurnRuntime(net,SCALE)
    ids=groups(net,rt)
    print(net.n,net.W.nnz,{k:len(v) for k,v in ids.items()})
    src=np.unique(net.W[ids['DNa02']].indices)
    print(len(src), net.W[src].nnz)
    xs,ys=[],[]
    for folder in map(Path,('runs/r26-pair160','runs/r26-pair')):
        frames=load_npz(folder/'frames.npz')
        labels=read_json(folder/'labels.json')
        # Match azimuth and both classes. Subsample every other view.
        xs.extend(project(net,f,frames['fov']) for f in frames['frames'][::2])
        ys.extend(1 if c['case'].startswith('single') else -1 for c in labels[::2])
    rgb,mask=map(np.stack,zip(*xs))
    features=collect(net,rt,ids,rgb,mask,4)
    features['retina']=rgb[:,:,1:].reshape(len(rgb),-1)
    result={}
    y=np.array(ys)
    n=len(y)//2
    for key,x in features.items():
        a=x.astype(float)-x[:n].mean(0,dtype=float)
        gram=a@a[:n].T
        score=gram[n:]@np.linalg.solve(gram[:n]+.01*np.eye(n)*np.trace(gram[:n])/n,y[:n])
        result[key]=dict(correct=int(sum(score*y[n:]>0)),total=n)
    save_json(out,result)
    print(result)


if __name__=='__main__':
    run(Path('runs/r27-probe.json'))
