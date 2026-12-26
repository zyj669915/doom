"""Measure paired changes in the actual retinal projection, without changing the policy."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from static_enemy import ColourConnectome, arena, save_json, load_npz, read_json


def sampler():
    net=ColourConnectome()
    d=net.directions.astype(float)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    az=np.column_stack([-d[:,1],d[:,0],np.zeros(len(d))])
    az/=np.maximum(1e-12,np.linalg.norm(az,axis=1,keepdims=True))
    el=np.cross(d,az)
    # Nine rays, +/-1.5 degrees per axis, integrated into the same columns.
    dense=np.stack([d+np.tan(np.deg2rad(1.5))*(i*az+j*el)
                    for i in (-1,0,1) for j in (-1,0,1)])
    dense/=np.linalg.norm(dense,axis=2,keepdims=True)
    camera=np.array([0,0,0,0,0,120])
    def retina(frame):
        rgb,mask=arena.project_views(net.directions,[(frame,camera)],0)
        sub,valid=arena.project_views(dense.reshape(-1,3),[(frame,camera)],0)
        valid=valid.reshape(9,-1)
        avg=(sub.reshape(9,-1,3)*valid[:,:,None]).sum(0)/np.maximum(1,valid.sum(0)[:,None])
        return rgb,avg,mask
    return retina,len(d)


def probe(train,test,output):
    """Offline linear probe. Never called in the action path."""
    retina,_=sampler()
    def read(folder):
        z=load_npz(folder/'frames.npz')
        labels=read_json(folder/'labels.json')
        assert abs(z['fov']-120)<1
        for side in ['L','R']:
            x,y=[[a['yaw'] for a in labels if a['case']==name+side] for name in ('single','box')]
            assert len(x)==len(y)==26 and np.max(np.abs(np.subtract(x,y)))<.1
        samples=[]
        for frame in z['frames']:
            a,b,m=retina(frame)
            samples.append(np.stack([a[m,1:],b[m,1:]])-99/255)
        return np.array(samples).reshape(len(labels),2,-1),np.array([1 if a['case'].startswith('single') else -1 for a in labels])
    x,y=read(train)
    u,v=read(test)
    report={}
    for i,key in enumerate(('original','nine')):
        a=x[:,i]
        b=u[:,i]
        for normalize in (False,True):
            if normalize:
                a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
                b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-8)
            mean=a.mean(0)
            h=a-mean
            w=h.T@np.linalg.solve(h@h.T+.1*np.eye(len(h)),y)
            scores=(b-mean)@w
            report[key+('_normalized' if normalize else '')]=dict(
                enemy_correct=int(np.sum(scores[v==1]>0)),box_correct=int(np.sum(scores[v==-1]<0)),
                per_class=int(sum(v==1)),scores=scores.tolist())
    save_json(output,report)
    for key,item in report.items():
        print(key,item['enemy_correct'],item['box_correct'])


def audit(root, output, still):
    retina,total=sampler()
    def delta(x,y):
        a,b,mask=x
        c,d,_=y
        hit=lambda r: int(np.sum(mask & (np.max(abs(r),axis=1)>1/255)))
        return dict(columns=hit(a-c),nine_ray_columns=hit(b-d),
                    gb_columns=hit((a-c)[:,1:]),gb_l2=float(np.linalg.norm((a-c)[mask,1:])),
                    gb_l2_nine=float(np.linalg.norm((b-d)[mask,1:])))
    inputs={case.name:retina(np.asarray(Image.open(case/'000.png'))) for case in root.iterdir()
            if (case/'000.png').exists()}
    pairs=[('singleL','empty'),('singleR','empty'),('boxL','empty'),('boxR','empty'),
           ('singleL','boxL'),('singleR','boxR'),('left','boxR'),('right','boxL'),
           ('roomL','roomEmpty'),('roomR','roomEmpty')]
    result={a+'-'+b:delta(inputs[a],inputs[b]) for a,b in pairs}
    z=load_npz(still)
    assert abs(z['fov']-120)<1
    blank=retina(z['frames'][0])
    sweep=[dict(angle=float(a),**delta(retina(f),blank)) for f,a in zip(z['frames'][1:],z['angles'][1:])]
    print(total,int(blank[-1].sum()),result)
    print([(k,min(v),np.median(v),max(v)) for k in ('columns','nine_ray_columns') for v in [[r[k] for r in sweep]]])
    save_json(output,dict(total=total,visible=int(blank[-1].sum()),pairs=result,angle_sweep=sweep))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--still',type=Path,default=Path('runs/r25-frames/data.npz'))
    p.add_argument('--probe-test',type=Path)
    args=p.parse_args()
    if args.probe_test:
        probe(args.root,args.probe_test,args.output)
    else:
        audit(args.root,args.output,args.still)
