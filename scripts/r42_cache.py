from r41_fast import *
R=Path('runs/r42')
P=ROOT/'panel'
MB=ROOT/'campaign-mb'
EDGE=Path('runs/r40/edges/edges=mbon-predn.npz')
seeds=[11,23,47]
arms=['E','Eoff','Eshuffle']
def parent(s,k):return MB/f'{s}-{k}'/'epoch6.npz'
def cache(k):
    with np.load(R/(k+'.npz')) as z:return tuple(z[n] for n in ['rgb','proxies','mask'])
def main():
    assert (MB/'done.json').exists()
    cfg=json.loads((MB/'config.json').read_text())
    assert all(sha(P/f)==cfg[k] for f,k in [('seq.json','panel'),('train.npz','train'),('dev.npz','dev')])
    R.mkdir(exist_ok=True)
    doc,x=data(P)
    model=Fast(parent(11,'E'),EDGE)
    fr=Frames(P,doc,'seq4')
    for k,q in zip(['train','dev'],x):
        a,b,c=model.prepare(fr,q)
        np.savez(R/(k+'.npz'),rgb=a,proxies=b,mask=c)
        print(k,a.shape,b.shape,flush=True)
    (R/'input.json').write_text(json.dumps({str(p):sha(p) for p in [EDGE,P/'seq.json',R/'train.npz',R/'dev.npz']+[parent(s,k) for s in seeds for k in arms]},indent=1))
if __name__=='__main__':main()
