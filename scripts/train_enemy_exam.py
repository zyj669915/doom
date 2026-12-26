"""R26 internal synapse fitting on rendered positives and negatives."""
from pathlib import Path
import argparse
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import minimize
from static_enemy import (ColourConnectome, StaticTurnRuntime, SCALE, groups, features, project,
                          load_npz, save_npz, save_json, read_json)


def fit(data, out, previous=None):
    out.mkdir(parents=True,exist_ok=False)
    net=ColourConnectome()
    rt=StaticTurnRuntime(net,SCALE)
    ids=groups(net,rt)
    dst=ids['DNa02']
    w=net.W[dst].tocoo()
    keep=np.isin(w.col,np.r_[ids['central'],ids['VP']])
    w=coo_matrix((w.data[keep],(w.row[keep],w.col[keep])),shape=w.shape)
    labels=read_json(data/'labels.json')
    z=load_npz(data/'frames.npz')
    rgb,mask=map(np.stack,zip(*(project(net,f,z['fov']) for f in z['frames'])))
    parts=[]
    for i in range(0,len(rgb),8):
        parts.append(features(net,rt,dst,w,rgb[i:i+8],mask[i:i+8],8))
        print(i,flush=True)
    turn,jac=[np.concatenate(a,axis=1) for a in zip(*[(np.stack([x[0] for x in p]),
                                                        np.stack([x[1] for x in p])) for p in parts])]
    if previous:
        first=load_npz(previous/'frozen.npz')
        for name,value in [('target',dst[w.row]),('source',w.col),('original',w.data)]:
            np.testing.assert_array_equal(first[name],value)
        turn=np.concatenate([first['turn'],turn],axis=1)
        jac=np.concatenate([first['jac'],jac],axis=1)
        labels=read_json(previous/'proxy.json')['labels']+labels
    save_npz(out/'frozen.npz',turn=turn,jac=jac,target=dst[w.row],source=w.col,original=w.data)
    solve(out,labels,previous is not None)


def solve(out,labels,combined=False):
    z=load_npz(out/'frozen.npz')
    turn,jac=z.pop('turn'),z.pop('jac')
    error=np.array([c['error'] or 0 for c in labels])
    desired=.105*np.tanh(error/6)
    weight=np.where(error==0,20,np.where(abs(error)<2,6,1))
    weight=weight[None,:]*np.array([.15,.4,.6,.8,1,1,1,2])[:,None]
    if combined:
        # Persistent motor bias accumulates even when each pulse is tiny.
        weight[:,error==0]*=np.array([.25,.5,1,2,4,6,8,10])[:,None]
        weight[:,(error==0) & (np.abs([c['yaw'] for c in labels])<.5)]*=3
    a=(jac*np.sqrt(weight[:,:,None])).reshape(-1,jac.shape[-1])
    b=((turn-desired)*np.sqrt(weight)).ravel()
    def loss(d):
        diff=a@d+b
        return diff@diff+1e-6*(d@d), 2*(a.T@diff+1e-6*d)
    opt=minimize(loss,np.zeros(a.shape[1]),method='L-BFGS-B',bounds=[(-.9,3)]*a.shape[1],
                 jac=True,options=dict(maxiter=1600,ftol=1e-12))
    pred=turn+jac@opt.x
    print(opt.message,np.round(pred[-1],3))
    save_npz(out/'edges.npz',gain=1+opt.x,**z)
    save_json(out/'proxy.json',dict(labels=labels,desired=desired.tolist(),proxy=pred.tolist(),
                                  optimizer=str(opt.message)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--previous',type=Path)
    args=p.parse_args()
    fit(args.data,args.out,args.previous)
