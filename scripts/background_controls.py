"""Additional empty-room controls from other angles, with separate fitting and test inputs."""
from neural_static_fit import *
from PIL import Image

def controls(test):
    angles=[0,-7,7,-23,23] if test else [0,-6,6,-8,8,-22,22,-24,24,-12,12,-16,16]
    roots=['r28-hold-room','r28-hold-flat'] if test else ['r28-230','r28-190']
    blue=Path('runs')/('r29-test' if test else 'r29-train')
    cfg=read_json(blue/'cases.json')
    assert cfg['training']!=test
    imgs=load_npz(blue/'frames.npz')['frames']
    for root,brick in zip(roots,[True,False]):
        for k,kind in [(0,'empty'),(9104,'marine'),(-1,'blue')]:
            if k>=0:
                z=load_npz(Path('runs')/root/f'{k}.npz')
            for a in angles:
                if k>=0:
                    i=np.argmin(abs(z['angles']-a))
                    assert abs(z['angles'][i]-a)<.2
                    f=z['frames'][i]
                else:
                    i=next(i for i,r in enumerate(cfg['rows']) if r['view']==a and r['brick']==brick and r['side']==0)
                    f=imgs[i]
                yield f,dict(kind=kind,angle=a,enemy=False,brick=brick)

def create(test):
    root=Path('runs')/('r33-controls' if test else 'r33-train-neg')
    root.mkdir(exist_ok=False)
    pairs=list(controls(test))
    if not test:
        pairs.extend((np.array(Image.open(Path('runs/r26-exam')/k/'000.png')),dict(kind=k,enemy=False,angle=0)) for k in ['boxL','boxR'])
    imgs,labels=zip(*pairs)
    save_npz(root/'frames.npz',frames=imgs)
    save_json(root/'labels.json',labels)
    net,rt,*_=init(Path('runs/r27-c/half.npz'))
    rgb,m,p=input_series(net,rt,imgs)
    save_npz(root/'fixed.npz',rgb=rgb,mask=m,proxy=p)

if __name__=='__main__':
    create(True)
    create(False)
