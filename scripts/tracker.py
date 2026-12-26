"""R30: a trained hybrid steering controller. Perception has no access to game pose or actor labels."""
from pathlib import Path
from collections import deque
import numpy as np
from scipy.optimize import lsq_linear
from train_tracker import read_json,load_npz,save_json,save_npz,project,StaticTurnRuntime,ColourConnectome,SCALE,apply_checkpoint
from roster_exam import StaticRecognizer
from roster_vision import ROSTER,scores,GRID,F

VISION=Path('runs/r29-model')
BRAIN=Path('runs/r27-c/half.npz')


class Sensor:
    def __init__(self):
        self.eye=StaticRecognizer(VISION)
        self.net=ColourConnectome()
        apply_checkpoint(self.net,BRAIN)
        self.motor=StaticTurnRuntime(self.net,SCALE)

    def read(self,frame):
        evidence=scores(frame,self.eye.m)
        rgb,mask=project(self.net,frame,120.)
        motor=self.motor.step(rgb,mask)['turn']
        return evidence,motor


def peaks(evidence):
    pos=evidence[:,:len(ROSTER)]
    neg=evidence[:,len(ROSTER):].max(1)
    val=pos.max(1)
    rank=val-.55*np.maximum(.48,neg)
    result=[]
    for i in np.argsort(-rank):
        if any(abs(GRID[i]-p['x'])<18 for p in result):
            continue
        result.append(dict(x=float(GRID[i]),kind=list(ROSTER)[pos[i].argmax()],
                           bearing=float(np.degrees(np.arctan2(159.5-GRID[i],F))),
                           rank=float(rank[i]),similarity=float(val[i]),margin=float(val[i]-neg[i])))
        if len(result)==4:
            break
    return result


class Velocity:
    def __init__(self):
        self.history=deque(maxlen=5)

    def observe(self,bearing,rotation):
        self.history.append(bearing+rotation)
        if len(self.history)<2:
            return 0.
        return float(np.clip((self.history[-1]-self.history[0])/(len(self.history)-1),-1.8,1.8))


def feature(bearing,velocity,motor):
    return np.array([np.clip(bearing,-14,14),velocity,np.clip(motor*15,-2.5,2.5)])


def fit(folder,out):
    labels=read_json(folder/'labels.json')
    if not (out/'activity.npz').exists():
        out.mkdir(parents=True,exist_ok=False)
        sensor=Sensor()
        data=load_npz(folder/'motion.npz')
        activity=[]
        for i,(frame,row) in enumerate(zip(data['frames'],labels,strict=True)):
            if not i or labels[i-1]['trial']!=row['trial']:
                sensor.motor.reset()
                print(i,flush=True)
            activity.append(sensor.read(frame))
        save_npz(out/'activity.npz',scores=np.stack([p[0] for p in activity]),
                 motor=np.array([p[1] for p in activity]))
    data=load_npz(out/'activity.npz')
    x,y,negative,positive=[],[],[],[]
    for i,(s,m,row) in enumerate(zip(data['scores'],data['motor'],labels,strict=True)):
        if not i or labels[i-1]['trial']!=row['trial']:
            velocity=Velocity()
            rotation=0.
        p=peaks(s)[0]
        if row['angle'] is None:
            negative.append(p['margin'])
        elif abs(p['bearing']-row['angle'])<3:
            positive.append(p['margin'])
            v=velocity.observe(p['bearing'],rotation)
            x.append(feature(p['bearing'],v,m))
            y.append(.73*np.clip(row['angle'],-14,14)+row['drift'])
        else:
            velocity=Velocity()
        rotation+=row['dyaw']
    # Keep a bounded contribution from the original DNa02 command.
    res=lsq_linear(x,y,bounds=([.35,0,.08],[.95,1.2,.35]))
    cutoff=max(-.04,min(.09,max(negative)+.025))
    info=dict(weights=res.x.tolist(),threshold=cutoff,used=len(y),negative_peak=max(negative),
              positive_min=min(positive),rmse=float(np.sqrt(np.mean(res.fun**2))),
              brain=str(BRAIN),vision=str(VISION))
    print(info)
    save_json(out/'policy.json',info)


if __name__=='__main__':
    fit(Path('runs/r30-motion-train'),Path('runs/r30-fit'))

class Tracker:
    """Search with relative yaw feedback, confirm twice, then track one visual target."""
    def __init__(self,sensor,policy):
        self.sensor=sensor
        self.weights=np.array(policy['weights'])
        self.cutoff=policy['threshold']
        self.sensor.motor.reset()
        self.velocity=Velocity()
        self.rotation=0.
        self.pending=None
        self.target=None
        self.missing=0
        self.index=0
        self.speed=0.
        self.contrast=load_npz(Path(policy['contrast']))['w'] if 'contrast' in policy else None
        self.faint=False
        self.last_kind=None

    def step(self,frame,dyaw):
        self.rotation+=dyaw
        evidence,raw=self.sensor.read(frame)
        choices=peaks(evidence)
        candidates=[p for p in choices if p['margin']>=self.cutoff and p['similarity']>.44 and abs(p['bearing'])<36]
        if self.contrast is not None:
            from track_contrast import profile
            locked=self.target is not None
            candidates=[p for p in choices if p['kind']!=58 and abs(p['bearing'])<32
                        and p['similarity']>.46 and p['margin']> (.035 if locked else
                          max(self.cutoff,.13 if p['kind']==7 and self.pending is None else .09))]
            # Bridge weak matches only near the predicted location of the same object.
            if locked and not self.faint and not candidates:
                p=choices[0]
                if (p['kind']==self.last_kind and p['similarity']>.55 and p['margin']>-.10
                    and abs(p['bearing']+self.rotation-self.target-self.speed)<3
                    and evidence[np.argmin(abs(GRID-p['x'])),-2]<.70):
                    candidates=[p]
            if not candidates or self.faint:
                response=profile(frame)@self.contrast
                bearings=np.degrees(np.arctan2(159.5-GRID,F))
                allowed=abs(bearings)<28
                if locked:
                    allowed &= abs(bearings+self.rotation-self.target-self.speed)<5
                i=np.argmax(np.where(allowed,response,-np.inf))
                # Require joint evidence from the trained low-contrast filter and visual library.
                if (allowed[i] and response[i]>(.115 if locked else .20)
                    and evidence[i,list(ROSTER).index(58)]>(.32 if locked else .46)
                    and evidence[i,-2]<(.80 if locked else .61)
                    and (locked or evidence[i,-1]<.74)):
                    faint=dict(kind=58,x=float(GRID[i]),bearing=float(bearings[i]),contrast=float(response[i]))
                    candidates=[faint] if self.faint or not candidates else candidates
        mode='search'
        selected=None
        cmd=0.
        if self.target is not None:
            self.target+=self.speed
            close=[p for p in candidates if abs(p['bearing']+self.rotation-self.target)<7]
            if close:
                selected=min(close,key=lambda p:abs(p['bearing']+self.rotation-self.target))
            else:
                self.missing+=1
                mode='lost'
                if self.missing>=4:
                    self.target=None
                    self.faint=False
                    self.velocity=Velocity()
                    self.speed=0.
        elif candidates:
            p=candidates[0]
            if self.pending is not None and abs(p['bearing']+self.rotation-self.pending)<4:
                selected=p
                self.pending=None
            else:
                self.pending=p['bearing']+self.rotation
                mode='confirm'
        else:
            self.pending=None
            # A bounded scan is independent of the position of any friendly actor.
            goals=(88.,-88.,0.)
            if self.index<len(goals) and abs(goals[self.index]-self.rotation)<1.2:
                self.index+=1
            if self.index<len(goals):
                cmd=float(np.clip(goals[self.index]-self.rotation,-11,11)/15)
            else:
                mode='idle'
        if selected:
            mode='track'
            self.missing=0
            a=selected['bearing']
            # The widest sprite has multiple local maxima across its body.
            # Dampen isolated jumps relative to its predicted centre.
            if selected['kind']==7 and self.last_kind==7 and self.target is not None:
                predicted=self.target-self.rotation
                if abs(a-predicted)>1.9:
                    a=predicted+.25*(a-predicted)
                    selected=dict(selected,observed=selected['bearing'],bearing=a,
                                  x=float(159.5-F*np.tan(np.deg2rad(a))))
            self.target=self.rotation+a
            self.faint=selected['kind']==58
            self.last_kind=selected['kind']
            self.speed=self.velocity.observe(a,self.rotation)
            cmd=float(np.clip(self.weights@feature(a,self.speed,raw),-11,11)/15)
        return dict(mode=mode,command=cmd,pick=selected,peak=choices[0],velocity=self.speed,
                    motor=raw,rotation=self.rotation)
