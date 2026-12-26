"""Record current into DNa02. No fitting. Preserve fixed neural steps and raw scale."""
from r49_trace import *
from r48_train import labels
def main():
    p=F/'verified/sup.npz'
    e=Path('runs/r40/edges/edges=to-dna02.npz')
    m=Fast(p,e)
    assert m.E==1130 and np.isin(m.tar,m.dst).all()
    ids=np.r_[np.load(G/'train_ids.npy'),640:656,672:688]
    np.save(G/'motor_ids.npy',ids)

    for i in range(3):
        dest=G/f'current{i}.npz'
        if dest.exists():continue
        tr=records('train')
        c=batchdata(m,[tr[j] for j in ids[i*32:i*32+32]])
        a,b,mask=c
        net=m.net;alpha=net.alpha
        h=net.state(32)
        drive=net.drive(a[0],visible=np.tile(mask,(32,1)))
        # Sensitivity of direct incoming currents, holding recurrent presynaptic trajectories fixed.
        coeff=np.where(m.tar==m.dst[0],1.,-1.)*net.W.data[m.pos]*(15/SCALE)
        trace=np.zeros((32,m.E))
        turns=[];deriv=[];currents=[]
        for pr in b:
            for _ in range(5):
                h[m.rt.ridx]=pr
                z=np.tanh(m.W@h+drive)
                cur=h[m.src].T*coeff
                trace=(1-alpha)*trace+alpha*cur*(1-z[m.tar].T**2)
                h=(1-alpha)*h+alpha*z
            currents.append(cur)
            deriv.append(trace)
            turns.append((h[m.dst[0]]-h[m.dst[1]])*15/SCALE)
        turns=np.array(turns)
        assert abs(turns).max()<15
        np.savez(dest,turn=turns,j=np.stack(deriv).astype('f'),cur=np.stack(currents).astype('f'),a=a[0],b=b,mask=mask)
        print(i,turns.mean(1),time.strftime('%T'),flush=True)
if __name__=='__main__':main()

