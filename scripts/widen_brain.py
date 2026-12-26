from pathlib import Path
import numpy as np
from static_enemy import ColourConnectome,StaticTurnRuntime,SCALE,groups,load_npz,save_npz,apply_checkpoint

def widen(base,out):
    net=ColourConnectome()
    rt=StaticTurnRuntime(net,SCALE)
    dst=groups(net,rt)['DNa02']
    old=load_npz(base)
    incoming=net.W[dst].tocoo()
    mid=np.setdiff1d(incoming.col,dst)
    w=net.W[mid].tocoo()
    apply_checkpoint(net,base)
    diff=(net.W[dst[0],mid].toarray()-net.W[dst[1],mid].toarray()).ravel()
    take=np.argsort(-abs(w.data*diff[w.row]))[:60000]
    weights={(int(t),int(s)):(o,g) for t,s,o,g in zip(old['target'],old['source'],old['original'],old['gain'])}
    for t,s,o in zip(dst[incoming.row],incoming.col,incoming.data):
        weights.setdefault((int(t),int(s)),(o,1.))
    for i in take:
        weights.setdefault((int(mid[w.row[i]]),int(w.col[i])),(w.data[i],1.))
    keys=sorted(weights,key=lambda k:k[0] not in dst)
    t,s=map(np.array,zip(*keys))
    o,g=map(np.array,zip(*(weights[k] for k in keys)))
    save_npz(out,target=t,source=s,original=o,gain=g)
    print(len(t))

if __name__=='__main__':
    widen(Path('runs/r31-a/brain.npz'),Path('runs/r31-a/wide.npz'))
