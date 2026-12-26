"""Live world with frozen actors. Only the brain sees camera RGB. Pose is for scoring."""
from pathlib import Path
import argparse,hashlib
import numpy as np
from brain_tracking import Brain,arena,save_npz,save_json,check
from roster import stage,ROSTER,ALLY
from team_uniform import uniform_stage
from static_enemy import read_json
from tracking_cases import act

N=32
def suite():
    return {name+suffix:dict(kind=k,angle=a) for k,name in [*ROSTER.items(),(ALLY,'marine'),(-1,'blue'),(0,'empty')] for suffix,a in [('R',-15),('L',15)]}

def assess(rows,trial):
    angles=np.array([r['error'] for r in rows])
    yaw=np.array([r['yaw'] for r in rows])
    assert len(rows)==N+1 and abs(angles[0]-trial['angle'])<.1
    stop=bool(np.max(np.abs(np.diff(angles[-6:])))<.01)
    drift=float(np.max(np.abs(angles-angles[0])))
    if trial['kind'] not in ROSTER:
        return dict(drift=drift,stop=stop,passed=drift<=2 and stop)
    e=np.abs(angles)
    t=next((i for i,v in enumerate(e) if v<=2),None)
    end=float(e[-8:].max())
    return dict(first=t,last8=end,final=float(e[-1]),stop=stop,
                passed=bool(t is not None and t<=24 and end<=2 and stop))

def run(args):
    sim=Brain(args.model)
    digest=hashlib.sha256(args.model.read_bytes()).hexdigest()
    for name in args.cases or suite():
        case=suite()[name]
        k=case['kind']
        folder=args.out/name
        if (folder/'report.json').exists():
            prev=read_json(folder/'report.json')
            assert prev['hash']==digest and prev['brick']==args.brick
            continue
        folder.mkdir(parents=True,exist_ok=True)
        sim.motor.reset()
        rows=[];frames=[];proxies=[]
        stage_ctx=uniform_stage(folder,210,0,args.brick) if k==-1 else stage(folder,k,210,friend=k==ALLY,room=args.brick)
        with stage_ctx as g:
            for a in [0,-7,7,-15,15]:
                g.turn_to(-a,tol=.05)
                g.settle()
                if a==case['angle']: break
            assert abs(g.camera()[5]-120)<.1
            for j in range(N+1):
                frames.append(g.frame())
                x,y,yaw,_=g.pose()
                assert abs(x-48)<.1 and abs(y)<.1
                row=dict(x=x,y=y,yaw=yaw,error=float(arena.wrap(-yaw)),tic=g.game.get_episode_time())
                rows.append(row)
                if j<N:
                    cmd=sim.step(frames[-1])
                    if getattr(args,'cache_training',False):
                        proxies.append(sim.motor.state[sim.motor.ridx,0].copy())
                    row['command']=cmd
                    act(g,cmd)
        check(args.model)
        result=assess(rows,case)
        save_npz(folder/'frames.npz',frames=frames)
        if proxies:
            np.save(folder/'visual_state.npy',np.stack(proxies))
        save_json(folder/'report.json',dict(hash=digest,model=str(args.model),case=case,brick=args.brick,summary=result,rows=rows))
        print(name,result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--cases',nargs='+',choices=suite())
    p.add_argument('--brick',action='store_true')
    p.add_argument('--cache-training',action='store_true',help='Log T4/T5 activity after each decision')
    run(p.parse_args())
