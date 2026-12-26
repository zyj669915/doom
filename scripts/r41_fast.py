"""Cache only weight-independent sensory processing and fixed CSR structure."""
from r41_pilot import *
from numba import njit,prange

@njit(cache=True,parallel=True)
def sp32(ptr,col,w,x):
    # Independently accumulate each row in native CSR order.
    o=np.zeros((len(ptr)-1,32),np.float32)
    for i in prange(len(ptr)-1):
        for j in range(ptr[i],ptr[i+1]):
            for b in range(32):
                o[i,b]+=w[j]*x[col[j],b]
    return o

class Kernel(Batch):
    def __matmul__(self,x):
        if x.shape[1]==32:return sp32(*self.args,np.ascontiguousarray(x))
        return super().__matmul__(x)

class Fast(Temporal):
    def apply(self):
        w=self.net.W
        w.data[self.pos]=self.raw.data[self.pos]*self.gain()
        if not hasattr(self,'tp'):
            t=w.T.tocsr()
            self.tp=np.array([t.indptr[s]+np.searchsorted(t.indices[t.indptr[s]:t.indptr[s+1]],d) for s,d in zip(self.src,self.tar)])
            assert np.array_equal(t.indices[self.tp],self.tar)
            self.WT=Kernel(t)
            self.W=Kernel(w)
        self.WT.W.data[self.tp]=w.data[self.pos]

    def prepare(self,fr,x):
        # reuse only if neither retina nor the graded T4/T5 model is trained
        rt=self.rt
        proxies=[];rgbs=[]
        for off in range(0,len(x['start']),32):
            ids=np.arange(off,min(off+32,len(x['start'])))
            a,vis=batch(fr,x,ids)
            g=np.repeat(rt.grey,len(ids),axis=1)
            blank=rt.grey.copy()
            seq=[]
            for f in a:
                lum=contrast_input(f,vis)
                g=rt._advance(g,lum)
                blank=rt._advance(blank,np.full_like(lum[:1],.5))
                seq.append(np.clip((np.maximum(g[rt.gidx],0)-np.maximum(blank[rt.gidx],0))*rt.scale,-1,1))
            proxies.append(np.stack(seq));rgbs.append(a)
        return np.concatenate(rgbs,axis=1),np.concatenate(proxies,axis=2),fr.mask

    def calc(self,cache,ids,jac=True,trace=False):
        rgb,proxies,mask=cache
        T=len(rgb);B=len(ids)
        h=self.net.state(B)
        hlog=[];slopes=[];turn=[]
        e=np.zeros((self.E,B),'f') if trace else None
        k=self.net.alpha
        for a,p in zip(rgb,proxies):
            drive=self.net.drive(a[ids],visible=np.tile(mask,(B,1)))
            for j in range(5):
                h[self.rt.ridx]=p[:,ids]
                z=np.tanh(self.W@h+drive)
                if jac:
                    slopes.append(1-z*z)
                    hlog.append(h[self.src])
                nxt=(1-k)*h+k*z
                if trace:
                    e*=.9
                    e+=h[self.src]*(nxt[self.tar]-h[self.tar])
                h=nxt
            turn.append((h[self.dst[0]]-h[self.dst[1]])*15/SCALE)
        self.last=h
        turn=np.stack(turn)
        y=np.clip(turn,-15,15).sum(0)*(4./T)
        if not jac:return y,None,e
        mat=np.zeros((self.E,B),'f')
        v=np.zeros_like(h)
        for j in reversed(range(len(hlog))):
            if j%5==4:v[self.dst]+=np.array([[15.],[-15.]])/SCALE*(4./T)*(abs(turn[j//5])<15)
            q=k*slopes[j]*v
            mat+=q[self.tar]*hlog[j]*self.orig[:,None]
            if j:
                v=(1-k)*v+self.WT@q
                v[self.rt.ridx]=0
        return y,mat,e

def bench():
    path=ROOT/'panel'
    doc,(tr,dev)=data(path)
    fr=Frames(path,doc,'seq4')
    model=Fast(BASE,EDGES)
    ids=Pool(tr,np.random.default_rng(11),8).batch()
    a,m=batch(fr,tr,ids)
    model.u=np.random.default_rng(5).normal(0,.002,model.E).astype('f');model.apply()
    np.testing.assert_array_equal(model.net.W.T.tocsr().data,model.WT.W.data)
    model.W@model.net.state(32)
    t=time.perf_counter()
    y,j,e=model.forward_frames(a,m,trace=True)
    t1=time.perf_counter()
    cache=model.prepare(fr,tr)
    t2=time.perf_counter()
    b,l,f=model.calc(cache,ids,trace=True)
    t3=time.perf_counter()
    np.testing.assert_allclose(b,y,atol=1e-5)
    np.testing.assert_allclose(l,j,atol=2e-5)
    np.testing.assert_allclose(f,e,atol=1e-6)
    r=dict(original=t1-t,prepare=t2-t1,cached=t3-t2,errors=[float(np.max(np.abs(x-z))) for x,z in [(b,y),(l,j),(f,e)]])
    print(r);(ROOT/'bench.json').write_text(json.dumps(r,indent=1))
if __name__=='__main__':bench()
