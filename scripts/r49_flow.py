"""Quantify side-independent and signed currents, with repeated samples marked."""
from r49_trace import *
from collections import Counter
def main():
    z=[np.load(G/f'current{i}.npz') for i in range(3)]
    y=np.hstack([s['turn'] for s in z])
    j=np.concatenate([s['j'] for s in z],axis=1).astype(float)
    graph,manifest=read_graph(DEFAULT_ROOT)
    types=np.array(manifest['strings']['type'])[graph['neuron_type']]
    src=np.load('runs/r40/edges/edges=to-dna02.npz')['source']
    names=types[src]
    s=np.tile([1,-1],32)
    def summary(a):
        return dict(bias=a.mean(1).tolist(),gap=(2*(a*s).mean(1)).tolist(),spread=a.std(1).tolist())
    rec=dict(total=summary(y[:,:64]),sum_error=float(abs(j.sum(2)-y).max()),names={})
    for name in np.unique(names):
        cur=j[:,:64,names==name].sum(2)
        rec['names'][str(name)]=summary(cur)
    rec['largest_bias']=[k for k in sorted(rec['names'],key=lambda n:-np.linalg.norm(rec['names'][n]['bias']))[:8]]
    rec['largest_gap']=[k for k in sorted(rec['names'],key=lambda n:-np.linalg.norm(rec['names'][n]['gap']))[:8]]
    print('bias,gap',rec['total'],'error',rec['sum_error'])
    for k in rec['largest_bias'][:5]:print(k,np.round(rec['names'][k]['bias'],3),np.round(rec['names'][k]['gap'],3))
    save(G/'flow.json',rec)
if __name__=='__main__':main()
