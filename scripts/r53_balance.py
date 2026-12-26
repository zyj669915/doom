from r53_refine import *
def main():
    m=Fast(BASE,EDGE)
    x,y,t=dataset(16)
    for i in range(20):
        p=R/f'neg{i}.npz'
        if not p.exists():
            with np.load(f'runs/r48/batch/train{i}.npz') as z:
                if 'a' in z.files:a,b,mask=z['a'],z['b'],z['mask']
                else:
                    from r48_jac import batchdata
                    a,b,mask=batchdata(m,records('train')[32*i:32*i+32]);a=a[0]
                res=record(m,a,b,mask)
                np.savez(p,j=res['j'].sum(0),y=res['y'].sum(0))
        with np.load(p) as z:
            x=np.vstack([x,z['j']]);y=np.r_[y,z['y']];t=np.r_[t,np.full(32,np.nan)]
        print(i,time.strftime('%H:%M:%S'),flush=True)
    zz=[load(i) for i in range(32,36)]
    for tag in ['balance','control']:
        u=solve(x,y,t,1.4,tag=='control')
        p=R/(tag+'.npz')
        print(tag,checked(m,BASE,p,u),flush=True)
        res=evaluate(m,p,zz)
        np.save(R/(tag+'_dev.npy'),res);print(tag,stats(res),flush=True)
if __name__=='__main__':main()
