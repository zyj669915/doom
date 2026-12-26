"""Static sensory learning, no learned parameters except original graph gains."""
from pathlib import Path
import numpy as np
from numba import njit,prange,set_num_threads
from static_enemy import (ColourConnectome,StaticTurnRuntime,apply_checkpoint,project,
    groups,SCALE,contrast_input,NEURAL_SUBSTEPS,load_npz,save_npz,save_json,read_json)
from neural_guard import check
import sys,time

@njit(cache=True,parallel=True)
def product(ptr,col,w,x):
    out=np.zeros((len(ptr)-1,x.shape[1]),np.float32)
    for i in prange(len(ptr)-1):
        for j in range(ptr[i],ptr[i+1]):
            for b in range(x.shape[1]):
                out[i,b]+=w[j]*x[col[j],b]
    return out

class Batch:
    def __init__(self,W):
        self.W=W
        self.args=W.indptr,W.indices,W.data
    def __matmul__(self,x):
        if x.shape[1]==1:
            return self.W@x
        return product(*self.args,np.ascontiguousarray(x))

def init(base):
    set_num_threads(5)
    check(base)
    net=ColourConnectome()
    raw=net.W.copy()
    apply_checkpoint(net,base)
    rt=StaticTurnRuntime(net,SCALE)
    dst=groups(net,rt)['DNa02']
    return net,rt,dst,raw

def input_series(net,rt,frames):
    rgb,mask=map(np.stack,zip(*(project(net,f,120) for f in frames)))
    lum=contrast_input(rgb,mask)
    g=np.repeat(rt.grey,len(frames),axis=1)
    neutral=rt.grey.copy()
    rt.W=Batch(rt.W)
    proxies=[]
    for i in range(7):
        g=rt._advance(g,lum)
        neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxies.append(np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1))
        print('retina',i,time.strftime('%T'),flush=True)
    return rgb,mask,np.stack(proxies)

def cache(d):
    path=Path('runs')/f'r33-train-{d}'
    net,rt,dst,raw=init(Path('runs/r27-c/half.npz'))
    f=load_npz(path/'frames.npz')['frames']
    rgb,m,p=input_series(net,rt,f)
    save_npz(path/'fixed.npz',rgb=rgb,mask=m,proxy=p)

if __name__=='__main__':
    for d in sys.argv[1:]: cache(d)
