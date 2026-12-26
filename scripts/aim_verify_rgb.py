"""Independent batched replay from logged camera pixels, ignoring saved visual states."""
from aim_grad import *
import hashlib
def verify(folder,model):
    if not __debug__:raise RuntimeError('Assertions required')
    audit=read_json(folder/'audit.json')
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    assert audit['hash']==digest and audit['stats']['passed']==40
    net,rt,dst,raw=init(model)
    images=[];expected=[]
    for case in suite():
        p=folder/case
        assert hashlib.sha256((p/'frames.npz').read_bytes()).hexdigest()==audit['movies'][case]
        assert hashlib.sha256((p/'report.json').read_bytes()).hexdigest()==audit['reports'][case]
        images.append(load_npz(p/'frames.npz')['frames'][:-1])
        expected.append([r['command'] for r in read_json(p/'report.json')['rows'][:-1]])
    W=Batch(net.W);rt.W=Batch(rt.W)
    g=np.repeat(rt.grey,len(images),axis=1)
    neutral=rt.grey.copy()
    h=net.state(len(images));outputs=[]
    for frames in zip(*images,strict=True):
        rgb,mask=map(np.stack,zip(*(project(net,f,120.) for f in frames)))
        lum=contrast_input(rgb,mask)
        g=rt._advance(g,lum)
        neutral=rt._advance(neutral,np.full_like(lum[:1],.5))
        proxy=np.clip((np.maximum(g[rt.gidx],0)-np.maximum(neutral[rt.gidx],0))*rt.scale,-1,1)
        drive=net.drive(rgb,visible=mask)
        for _ in range(NEURAL_SUBSTEPS):
            h[rt.ridx]=proxy
            h=(1-net.alpha)*h+net.alpha*np.tanh(W@h+drive)
        outputs.append(np.clip((h[dst[0]]-h[dst[1]])/SCALE,-1,1))
    errors=np.abs(np.stack(outputs).T-np.array(expected))
    assert errors.shape==(40,32) and errors.max()<.0001
    result=dict(hash=digest,decisions=int(errors.size),max_abs_command_error=float(errors.max()),
                checkpoint_edges=int(len(np.load(model)['gain'])),original_edges=int(raw.nnz))
    print(result)
    save_json(folder/'rgb-replay.json',result)
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
