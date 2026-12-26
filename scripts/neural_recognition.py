"""Frozen-camera assay. Train existing synapses, score the unmodified DNa02 decoder."""
from pathlib import Path
import sys
import numpy as np
from train_brain_tracking import collect,fit
from static_enemy import load_npz,save_json,read_json,SCALE
from roster import ROSTER,ALLY
from static_enemy import ColourConnectome,StaticTurnRuntime,apply_checkpoint,features,groups,project

def cases(train):
    root=Path('runs/r28-230' if train else 'runs/r28-hold-room')
    team=Path('runs/r29-train' if train else 'runs/r29-test')
    cfg=read_json(team/'cases.json')
    assert cfg['training']==train and bool(read_json(root/'config.json').get('test'))!=train
    blue=load_npz(team/'frames.npz')['frames']
    for k in [*ROSTER,ALLY,0,-1]:
        if k!=-1:
            z=load_npz(root/f'{k}.npz')
            assert abs(float(z['fov'])-120)<1
        for side in [-1,1]:
            angle=side*(14 if train else 15)
            if k==-1:
                i=next(i for i,r in enumerate(cfg['rows']) if r['side']==0 and r['brick'] and r['view']==angle)
                frame=blue[i]
            else:
                i=np.argmin(abs(z['angles']-angle))
                assert abs(z['angles'][i]-angle)<.2
                frame=z['frames'][i]
            yield frame,dict(kind=ROSTER.get(k,{0:'empty',ALLY:'marine',-1:'blue'}.get(k)),angle=angle,enemy=k in ROSTER)

def train(out):
    seq=[[(f,r['angle'] if r['enemy'] else None,0)]*7 for f,r in cases(True)]
    out.mkdir(parents=True,exist_ok=False)
    collect(Path('runs/r27-c/half.npz'),[Path('runs/r28-230'),Path('runs/r29-train')],out,seq)
    fit(out,'brain',.000005,1.,960)

def evaluate(out,model,name):
    from scipy.sparse import coo_matrix
    from neural_guard import check
    check(model)
    net=ColourConnectome()
    apply_checkpoint(net,model)
    rt=StaticTurnRuntime(net,SCALE)
    dst=groups(net,rt)['DNa02']
    batch=list(cases(False))
    rgb,mask=map(np.stack,zip(*(project(net,f,120) for f,_ in batch)))
    hist=features(net,rt,dst,coo_matrix((2,net.W.shape[1])),rgb,mask,7)
    actual=np.clip(np.stack([h[0] for h in hist]),-1,1)
    rt.reset()
    np.testing.assert_allclose(actual[:,0],[rt.step(rgb[0],mask[0])['turn'] for _ in range(7)],atol=1e-6)
    check(model)
    rows=[]
    for (_,label),turns in zip(batch,actual.T.tolist(),strict=True):
        yaw=sum(turns)*15
        passed=yaw*np.sign(label['angle'])>=2 if label['enemy'] else abs(yaw)<=2
        rows.append(dict(**label,turns=turns,requested=yaw,passed=bool(passed)))
        if len(rows)%10==0: print(name,len(rows),flush=True)
    checks=[r for r in rows if not r['enemy']]
    enemies=[r for r in rows if r['enemy']]
    paired=sum(all(r['passed'] for r in rows if r['kind']==kind) for kind in ROSTER.values())
    isolated=sum(all(r['passed'] for r in rows if r['kind']==kind or not r['enemy']) for kind in ROSTER.values())
    summary=dict(direction=sum(r['passed'] for r in enemies),both=paired,controls=sum(r['passed'] for r in checks),paired=isolated)
    print(name,summary)
    save_json(out/(name+'.json'),dict(model=str(model),summary=summary,rows=rows))

if __name__=='__main__':
    out=Path('runs/r32-static')
    if 'train' in sys.argv: train(out)
    if 'test' in sys.argv: evaluate(out,out/'brain.npz','test')
    if 'base' in sys.argv: evaluate(out,Path('runs/r27-c/half.npz'),'base')
