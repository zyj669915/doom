from r46_probe import *
verify()
m=Fast(BASE,ED)
doc,(tr,dv)=data(P)
for k,x in [('dev',dv),('train',tr)]:
    fr=Frames(P,doc,'static4')
    c=m.prepare(fr,x)
    assert np.all(c[0]==c[0][0])
    np.savez(F/(k+'.npz'),a=c[0],b=c[1],mask=c[2])
    print(k,flush=True)
