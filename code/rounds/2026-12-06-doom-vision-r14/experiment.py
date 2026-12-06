"""Train on visual observations, then evaluate frozen movement in non-combat layouts.

--engine doom uses the real ViZDoom engine. --engine synthetic is explicitly a
preflight ray-cast model, never presented as Doom evidence.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from arena import Arena,Layout,sweep,wrap,INTERFACE_VERSION,FOV
from colour_controller import ColourConnectome,chromatic_probe,fit_ridge,DEFAULT_ROOT


def teacher(layout,pose):
    x,y,yaw,_=pose
    if not layout.target:return np.zeros(2,np.float32)
    point=np.array([384.,layout.goal_y])
    if layout.obstacle_y is not None and x<205:
        side=1 if layout.goal_y>layout.obstacle_y else -1
        bypass=layout.obstacle_y+side*82
        if abs(y-bypass)>20 and x<115:
            point=np.array([108.,bypass])
        else:
            point=np.array([210.,bypass])
    dx,dy=point-np.array([x,y]);dist=np.hypot(dx,dy)
    err=wrap(np.degrees(np.arctan2(dy,dx))-yaw)
    turn=np.clip(err/35,-1,1)
    # Stop with clearance from the goal wall. Bypass waypoints need no stop.
    scale=np.clip((dist-48)/55,0,1) if point[0]==384. else 1.
    forward=scale*max(0,np.cos(np.deg2rad(err)))**2
    if point[0]==384. and dist<55: turn=forward=0.
    return np.array([turn,forward],np.float32)


class SyntheticArena:
    """Independent geometry preflight, not ViZDoom or hidden input to the network."""
    def __init__(self,layout,_where):
        self.layout=layout;self.x=48.;self.y=float(layout.start_y);self.yaw=float(layout.start_yaw)
        self.collisions=0
    def pose(self): return np.array([self.x,self.y,self.yaw,0.])
    def act(self,action):
        self.yaw=wrap(self.yaw+15*np.clip(action[0],-1,1));a=np.deg2rad(self.yaw)
        d=19*np.clip(action[1],0,1)
        if d<=0:return
        for delta in np.linspace(0,d,9)[1:]-np.linspace(0,d,9)[:-1]:
            x,y=self.x+delta*np.cos(a),self.y+delta*np.sin(a)
            hit=not (-48<x<368 and -240<y<240)
            if self.layout.obstacle_y is not None:
                hit|=(124<x<180 and abs(y-self.layout.obstacle_y)<54)
            if hit:self.collisions+=1;break
            self.x,self.y=x,y
    def close(self):pass
    def observe(self,directions):
        a=np.deg2rad(self.yaw);f,l,u=directions.T
        dx=f*np.cos(a)-l*np.sin(a);dy=f*np.sin(a)+l*np.cos(a);dz=u
        n=len(dx);best=np.full(n,np.inf);rgb=np.full((n,3),.5,np.float32)
        def surface(axis,pos,lower,upper,colour,goal=False):
            if axis=='x': direction,other,origin,origin2=dx,dy,self.x,self.y
            elif axis=='y':direction,other,origin,origin2=dy,dx,self.y,self.x
            else:raise ValueError(axis)
            t=np.divide(pos-origin,direction,out=np.full(n,np.inf),where=abs(direction)>1e-7)
            hit=origin2+t*other;z=41+t*dz
            take=(t>0)&(t<best)&(hit>=lower)&(hit<=upper)&(z>=0)&(z<=128)
            rgb[take]=colour
            if goal and self.layout.target:
                mark=take&(abs(hit-self.layout.goal_y)<28);rgb[mark]=[45/255,240/255,95/255]
            best[take]=t[take]
        # Uniform backdrop exactly matches the neutral reference. These are the
        # actual ray intersections, not a target feature given to the decoder.
        bg=[96/255]*3; block=[210/255,48/255,55/255]
        surface('x',384,-256,256,bg,True);surface('x',-64,-256,256,bg)
        surface('y',-256,-64,384,bg);surface('y',256,-64,384,bg)
        if self.layout.obstacle_y is not None:
            lo,hi=self.layout.obstacle_y-38,self.layout.obstacle_y+38
            surface('x',140,lo,hi,block);surface('x',164,lo,hi,block)
            surface('y',lo,140,164,block);surface('y',hi,140,164,block)
        rgb[~np.isfinite(best)]=bg
        return rgb,dict(covered=n,columns=n,max_position_drift=0.,synthetic=True,visible_mask=[True]*n)


def layouts(seed,count,tag):
    rng=np.random.default_rng(seed);out=[]
    for i in range(count):
        mode=i%4
        y=int(rng.choice([-1,1])*rng.integers(65,135)) if mode in (0,2) else int(rng.integers(-30,31))
        barrier=int(rng.integers(-24,25)) if mode==2 else None
        out.append(Layout(f'{tag}_{i:03}',seed+i,y,int(rng.integers(-22,23)),int(rng.integers(-18,19)),barrier,mode!=3))
    return out


def observation(arena,net,engine):
    return sweep(arena,net.directions) if engine=='doom' else arena.observe(net.directions)


def batch_observations(records,net):
    """Do not silently accept an actual camera observation without a mask."""
    rgb=np.stack([r[0] for r in records])
    mask=np.stack([np.asarray(r[1]['visible_mask'],dtype=bool) for r in records])
    if mask.shape!=rgb.shape[:2] or mask.shape[1]!=len(net.directions):
        raise ValueError('Camera visibility shape mismatch')
    return rgb,mask


def fit(net,args,training):
    features=[];targets=[]
    cls=Arena if args.engine=='doom' else SyntheticArena
    for start in range(0,len(training),args.batch):
        arenas=[cls(l,args.output/'maps') for l in training[start:start+args.batch]]
        state=net.state(len(arenas))
        try:
            for j in range(args.train_horizon):
                vis,mask=batch_observations([observation(a,net,args.engine) for a in arenas],net)
                state=net.step_rgb(vis,state,args.steps,visible=mask)
                actions=np.stack([teacher(a.layout,a.pose()) for a in arenas])
                features.append(state[net.outputs].T.copy());targets.append(actions)
                for a,u in zip(arenas,actions,strict=True):a.act(u)
        finally:
            for a in arenas:a.close()
        print('teacher rollouts',min(start+args.batch,len(training)),'/',len(training),flush=True)
    return fit_ridge(np.concatenate(features),np.concatenate(targets),reg=.008)


def evaluate(net,readout,args,cases,condition):
    cls=Arena if args.engine=='doom' else SyntheticArena
    arenas=[cls(l,args.output/'maps') for l in cases];state=net.state(len(arenas));tracks=[[] for _ in cases]
    max_drift=0.;min_coverage=len(net.directions)
    try:
        for j in range(args.horizon):
            records=[observation(a,net,args.engine) for a in arenas]
            max_drift=max(max_drift,max(r[1]['max_position_drift'] for r in records))
            min_coverage=min(min_coverage,min(r[1]['covered'] for r in records))
            rgb,mask=batch_observations(records,net)
            if condition=='blank':rgb.fill(96/255)
            state=net.step_rgb(rgb,state,args.steps,connected=condition!='no_edges',visible=mask)
            raw=state[net.outputs].T@readout
            act=np.clip(raw,[-1,0],[1,1])
            for a,u,raw_u,track,record in zip(arenas,act,raw,tracks,records,strict=True):
                before=a.pose();a.act(u);after=a.pose()
                d=float(np.hypot(384-after[0],a.layout.goal_y-after[1]));motion=float(np.linalg.norm(after[:2]-before[:2]))
                track.append(dict(t=j+1,action=u.tolist(),raw_action=raw_u.tolist(),pose=after.tolist(),yaw_delta=float(wrap(after[2]-before[2])),distance=d,motion=motion,
                                  coverage=record[1]['covered'],actuator=getattr(a,'last_act',None)))
    finally:
        for a in arenas:a.close()
    outcomes=[]
    for l,track,a in zip(cases,tracks,arenas,strict=True):
        initial_error=wrap(np.degrees(np.arctan2(l.goal_y-l.start_y,336))-l.start_yaw)
        arrived=min(x['distance'] for x in track)<75
        stopped=all(x['distance']<75 and x['motion']<3 and x['action'][1]<.15 for x in track[-5:])
        blocked=sum(x['action'][1]>.25 and x['motion']<1 for x in track)
        first_turn=next((x['yaw_delta'] for x in track if abs(x['yaw_delta'])>.5),0.)
        # Side choice for obstacle cases may differ from direct goal bearing by design.
        direction_ok=bool(np.sign(first_turn)==np.sign(initial_error)) if abs(initial_error)>8 and l.obstacle_y is None and l.target else None
        outcomes.append(dict(layout=vars(l),initial_error_deg=float(initial_error),first_turn_deg=first_turn,
                             turn_direction_correct=direction_ok,arrived=arrived,stopped=stopped,
                             blank_stopped=bool(not l.target and sum(x['motion'] for x in track)<5),
                             blocked_steps=blocked,synthetic_collision=getattr(a,'collisions',None),track=track))
    return dict(condition=condition,max_camera_drift=max_drift,min_eye_coverage=min_coverage,outcomes=outcomes)


def summary(result):
    rows=result['outcomes'];targets=[r for r in rows if r['layout']['target']];turn=[r for r in rows if r['turn_direction_correct'] is not None];obs=[r for r in targets if r['layout']['obstacle_y'] is not None]
    return dict(arrived=sum(r['arrived'] for r in targets),targets=len(targets),stopped=sum(r['stopped'] for r in targets),
                turn_correct=sum(r['turn_direction_correct'] for r in turn),turn_cases=len(turn),
                obstacle_arrived=sum(r['arrived'] for r in obs),obstacle_clear=sum(r['arrived'] and r['blocked_steps']==0 and (r['synthetic_collision'] in (None,0)) for r in obs),obstacle_cases=len(obs),
                blank_stopped=sum(r['blank_stopped'] for r in rows if not r['layout']['target']),blank_cases=sum(not r['layout']['target'] for r in rows))


def main(args):
    args.output.mkdir(parents=True,exist_ok=False)
    net=ColourConnectome(args.root,readout=args.readout,baseline=96/255,colour=not args.grayscale)
    print(net.stats,flush=True)
    colour=chromatic_probe(net);print('colour probe',colour,flush=True)
    train=layouts(81920,args.train,'train');test=layouts(92822,args.test,'test')
    model=fit(net,args,train)
    np.savez_compressed(args.output/'readout.npz',weight=model,body_ids=net.body_ids[net.outputs])
    report=dict(engine=args.engine,interface_version=INTERFACE_VERSION,requested_fov=FOV,settings=vars(args)|{'root':str(args.root),'output':str(args.output)},network=net.stats,chromatic_probe=colour,results={})
    for c in ('normal','blank','no_edges'):
        res=evaluate(net,model,args,test,c);res['summary']=summary(res);report['results'][c]=res
        print(c,res['summary'],flush=True)
        (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',choices=('doom','synthetic'),default='doom')
    p.add_argument('--root',type=Path,default=DEFAULT_ROOT);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--readout',choices=('dn','vnc'),default='vnc');p.add_argument('--grayscale',action='store_true')
    p.add_argument('--train',type=int,default=24);p.add_argument('--test',type=int,default=8);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--train-horizon',type=int,default=24);p.add_argument('--horizon',type=int,default=44);p.add_argument('--steps',type=int,default=5)
    main(p.parse_args())
