"""Exploratory train-only contrast: increase signed influence specific to correct reward history."""
from r42_bridge import *
from r40_paths import structure
def measure(m,c,parts):
    rgb,proxy,mask=c
    res={k:[] for k in parts}
    for i in range(0,len(rgb[0]),32):
        sl=slice(i,i+32)
        ids=np.arange(len(rgb[0]))[sl]
        h=m.net.state(len(ids));buf={k:[] for k in parts}
        for a,p in zip(rgb,proxy):
            drive=m.net.drive(a[sl],visible=np.tile(mask,(len(ids),1)))
            for _ in range(5):
                h[m.rt.ridx]=p[:,sl]
                h=(1-m.net.alpha)*h+m.net.alpha*np.tanh(m.W@h+drive)
            for k,v in parts.items():buf[k].append(h[v].copy())
        for k in parts:res[k].append(np.stack(buf[k]))
    return {k:np.concatenate(v,axis=2).astype(float) for k,v in res.items()}
def rms(x):return float(np.sqrt((x*x).mean()))
def main():
    doc,(tr,dv)=data(P)
    tc,dc=cache('train'),cache('dev')
    m=Fast(parent(11,'E'),EDGE)
    n=np.unique(np.load(ROOT/'dan-11/edges.npz')['target'])
    parts=dict(mbon=n,predn=np.unique(m.tar[np.isin(m.src,n)]),dn=m.dst)
    for s in seeds:
        f=R/f'seed{s}'
        if (f/'contrast.json').exists():continue
        if not (f/'train_jac.npz').exists():break
        djs=[];states=[]
        for k in arms:
            switch(m,s,k)
            if k=='E':jac=np.load(f/'train_jac.npz')['J']
            else:_,jac=run(m,tc,True)
            djs.append(jac.astype(float))
            if s==11:states.append(measure(m,tc,parts))
        result={'train_modulation':{},'out':{},'dev_contrast':{}}
        if states:
            for key in parts:
                x=states[0][key]
                span=rms(x-x.mean(2,keepdims=True))
                result['train_modulation'][key]=dict(n=len(parts[key]),span=span,
                  rms_E_vs_off=rms(x-states[1][key]),relative=rms(x-states[1][key])/max(span,1e-20),
                  rms_E_vs_shuffle=rms(x-states[2][key]))
        t=tr['action'].astype(int)-1
        # The target-dependent part only. Center and empty have zero signed target.
        diff=djs[0]-.5*(djs[1]+djs[2])
        sign=np.sign(t@diff)
        u=np.clip(96*.03*sign,np.log(.04),np.log(6.)).astype('f')
        result['positive_edges']=int(sum(sign>0))
        result['gradient_contrast_rms']=rms(diff)
        result['train_linear_margin_change']=float(np.mean(t*(diff@np.expm1(u))))
        ys=[]
        for k in arms:
            p=switch(m,s,k)
            write_model(m,p,f,k+'_contrast',u)
            y=run(m,dc)[0]
            ys.append(y)
            np.save(f/(k+'_contrast.npy'),y)
            result['out'][k]=metrics(y,dv)
        for j,k in enumerate(arms[1:],1):result['dev_contrast'][k]=contrast(ys[0],ys[j],dv)
        save(f/'contrast.json',result)
        print(s,result['train_modulation'],result['dev_contrast'],flush=True)
if __name__=='__main__':main()
