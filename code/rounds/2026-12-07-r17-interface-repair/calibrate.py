"""Independent non-task visual calibration for the two named interfaces."""
import argparse,json,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
LIVE=HERE.parent/'2026-12-07-fly-brain-live'
sys.path.insert(0,str(LIVE))
from named_runtime import ColourConnectome,VISUAL_BASELINE,NEURAL_SUBSTEPS
import named


def bank(net,seed,n=24):
    rng=np.random.default_rng(seed);az=np.arctan2(net.directions[:,1],net.directions[:,0]);el=np.arcsin(net.directions[:,2])
    frames=[np.full((len(az),3),VISUAL_BASELINE,np.float32)]
    for level in (.1,.25,.5,.75,.95):frames.append(np.full_like(frames[0],level))
    for i in range(n-len(frames)):
        phase=rng.uniform(-np.pi,np.pi);freq=rng.choice([1,2,3,4]);amp=rng.uniform(.08,.30);lum=np.clip(VISUAL_BASELINE+amp*np.cos(freq*az+phase)*np.cos(el),0,1)
        frame=np.repeat(lum[:,None],3,axis=1);frame[:,1]=np.clip(frame[:,1]+rng.uniform(-.1,.1),0,1);frames.append(frame.astype(np.float32))
    return np.stack(frames)


def sample(net,frames,modes):
    state=net.state(len(frames));mask=np.ones(frames.shape[:2],bool)
    for _ in range(5):state=net.step_rgb(frames,state,steps=NEURAL_SUBSTEPS,visible=mask)
    return {m:{k:state[v].sum(axis=0,dtype=np.float64) for k,v in idx.items()} for m,idx in modes.items()}


def run(output,calibration):
    net=ColourConnectome();modes={m:named.resolve_mode(net,m) for m in named.MODE_SLOTS}
    dev=sample(net,bank(net,17291),modes);test=sample(net,bank(net,98147),modes);out={};audit={}
    for m,raw in dev.items():
        move=np.maximum(raw['forward'],0)-(np.maximum(raw['back'],0) if m=='biological' else 0)
        diff=raw['right']-raw['left'];positive=raw['attack'][raw['attack']>1e-12]
        scal=dict(turn_scale=max(1e-10,float(np.percentile(abs(diff),95))),move_scale=max(1e-10,float(np.percentile(abs(move),95))),
                  attack_threshold=max(1e-10,float(np.percentile(positive,75))) if len(positive) else 1.)
        out[m]=scal;v=test[m];d=v['right']-v['left'];mv=np.maximum(v['forward'],0)-(np.maximum(v['back'],0) if m=='biological' else 0)
        audit[m]=dict(calibration_samples=len(diff),heldout=len(d),turn_saturation=float(np.mean(abs(d)>=scal['turn_scale'])),move_saturation=float(np.mean(abs(mv)>=scal['move_scale'])),attack_positive_dev=int(len(positive)),attack_above_threshold_heldout=int((v['attack']>=scal['attack_threshold']).sum()),neutral_raw={k:float(a[0]) for k,a in v.items()})
    result=dict(schema='named-activation-v2',baseline=VISUAL_BASELINE,substeps=NEURAL_SUBSTEPS,graph_manifest_sha256=net.stats['graph_manifest_sha256'],training_steps=0,method='fixed visual stimulus bank, no actions/rewards/targets',modes=out,audit=audit)
    calibration.parent.mkdir(parents=True,exist_ok=True)
    with calibration.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'calibration_report.json');p.add_argument('--calibration',type=Path,default=LIVE/'data'/'named_calibration_v2.json');a=p.parse_args();run(a.output,a.calibration)
