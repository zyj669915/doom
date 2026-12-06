"""A bounded, reward-only native Basic specialist with matched vision controls.

Training samples rewards for a short aim-then-fire action in the real engine.
The deployed head receives a single neural observation at episode opening.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import arena
from arena import Batch,cases
from fast_transport import RAW_WORKER, encode, encoded_worker
from game import write_gif
from settings import P
from train import dump
from vision import DEVICE,DIM,Vision

ANGLES=np.arange(-32,33,4,dtype=float)
TRAIN_LAYOUTS=28
HOLDOUT_LAYOUTS=16
INNER_TICS=28
RUN_SEEDS=(76501,76553)
TEST_SEED=79041


def group(games,visions,cases_and_angles,workspace,save_demo=False):
    bank,angles=zip(*cases_and_angles)
    lane_ids=list(range(len(bank)))
    frames=games.call("open",[(lane,(item,None,workspace,False)) for lane,item in enumerate(bank)])
    readouts={}
    for name,vision in visions.items():
        vision.reset(lane_ids)
        readouts[name]=vision.step(frames)[0][:len(bank)].clone()
    if all(outcome is None for outcome in angles):
        return readouts,frames
    result=advance(games,angles,frames,save_demo)
    return readouts,result


def advance(games,angles,frames,save_demo):
    remaining=np.asarray(angles,dtype=float).copy()
    active=set(frames)
    reward=np.zeros(len(angles),dtype=float)
    final=[None]*len(angles)
    demo=[]
    for tic in range(INNER_TICS):
        if save_demo and tic%2==0 and 0 in frames:
            demo.append(frames[0].copy())
        selected=[]
        for lane in sorted(active):
            turn=float(np.clip(remaining[lane],-6,6))
            remaining[lane]-=turn
            # Equal bounded attack opportunity. Stop early on the engine's terminal signal.
            shoot=float(tic>=7 and abs(remaining[lane])<1e-9)
            selected.append((lane,(turn,0.,0.,shoot)))
        if not selected:
            break
        observation=games.call("step",selected)
        frames={}
        for lane,(frame,_,done,values) in observation.items():
            reward[lane]+=values["native_reward"]
            final[lane]=values
            if done:
                active.remove(lane)
            else:
                frames[lane]=frame
    games.call("close",[(i,None) for i in range(len(angles))])
    return [{"score":float(r["kills"]*3+.45*r["hits"]-.035*r["shots"]+.012*value
                    -1.2*int(r["dead"])),
             "native_reward":float(value),"killed":bool(r["kills"]>=1 and not r["dead"]),
             "survived":not r["dead"],"shots":r["shots"],"hits":r["hits"],"angle":float(angle)}
            for r,value,angle in zip(final,reward,angles)], demo


def head(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(DIM,32),nn.SiLU(),nn.Linear(32,len(ANGLES))).to(DEVICE)


def train(model,data,rewards):
    opt=torch.optim.Adam(model.parameters(),lr=.012,weight_decay=.00015)
    for tick in range(180):
        score=model(data)
        points=nn.functional.smooth_l1_loss(score,rewards,beta=.3)
        preferred=(rewards/.35).softmax(dim=1)
        policy=-(preferred*score.log_softmax(1)).sum(1).mean()
        loss=points+.28*policy
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert next(model.parameters()).grad.device==DEVICE
        opt.step()
        yield tick+1,float(loss.detach())


@torch.no_grad()
def evaluate(games,vision,model,bank,workspace,angle=None,capture=False):
    result=[]
    for i in range(0,len(bank),vision.batch):
        subgroup=bank[i:i+vision.batch]
        values,frames=group(games,{"input":vision},[(c,None) for c in subgroup],workspace)
        if angle is None:
            moves=model(values["input"]).argmax(1).cpu().numpy()
            planned=ANGLES[moves]
        else:
            planned=np.full(len(subgroup),angle)
        records,media=advance(games,planned,frames,capture and i==0)
        result.extend(r|{"seed":c.seed} for r,c in zip(records,subgroup))
        if capture and i==0:
            write_gif(workspace/"demo.gif",media)
    return result


def totals(data):
    return {"success":sum(r["killed"] for r in data),"n":len(data),
            "hits":sum(r["hits"] for r in data),"shots":sum(r["shots"] for r in data),
            "reward":float(np.mean([r["native_reward"] for r in data])),
            "survived":sum(r["survived"] for r in data)}


def run(out,seed,batch):
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    bank=cases(seed,("native_basic",),TRAIN_LAYOUTS,"native_development")
    held=cases(TEST_SEED,("native_basic",),HOLDOUT_LAYOUTS,"native_holdout")
    assert not {c.seed for c in bank}&{c.seed for c in held}
    jobs=[(index,action) for index in range(len(bank)) for action in range(len(ANGLES))]
    reward=np.zeros((len(bank),len(ANGLES)),dtype=np.float32)
    features={key:torch.zeros((len(bank),DIM),device=DEVICE) for key in ("neural","photo")}
    detector={key:Vision(batch,key) for key in features}
    for vision in detector.values():
        vision.encode=encode
    evidence=[]
    started=time.perf_counter()
    with Batch(batch) as games:
        arena.worker=encoded_worker
        for start in range(0,len(jobs),batch):
            selected=jobs[start:start+batch]
            inputs,(outcomes,_)=group(games,detector,[(bank[ix],ANGLES[a]) for ix,a in selected],out)
            for lane,((i,a),row) in enumerate(zip(selected,outcomes)):
                reward[i,a]=row["score"]
                for key in features:
                    if a==0:
                        features[key][i]=inputs[key][lane]
                evidence.append(row|{"seed":bank[i].seed,"action_slot":a})
        arena.worker=RAW_WORKER
        elapsed=time.perf_counter()-started
        dump(out/"game_rewards.json",evidence)
        np.savez_compressed(out/"training_observations.npz",reward=reward,angles=ANGLES,
                            **{k:x.cpu().numpy() for k,x in features.items()})
        base=ANGLES[reward.mean(0).argmax()]
        constant=evaluate(games,detector["photo"],None,held,out,angle=base,capture=True)
        result={"seed":seed,"constant_angle":float(base),"constant":totals(constant),
                "data_collection_seconds":elapsed,"native_engine_starts":len(jobs),"inputs":{}}
        dump(out/"constant_holdout.json",constant)
        with (out/"loss.csv").open("x",newline="",encoding="utf-8") as file:
            writer=csv.writer(file,lineterminator="\n")
            writer.writerow(["input","iteration","loss"])
            for key in features:
                folder=out/key
                folder.mkdir()
                model=head(seed)
                t=time.perf_counter()
                losses=list(train(model,features[key],torch.as_tensor(reward,device=DEVICE)))
                train_time=time.perf_counter()-t
                updated=model.state_dict()
                torch.save({"model":updated,"input":key,"seed":seed,"angles":ANGLES.tolist()},folder/"native.pt")
                restored=head(seed+1)
                restored.load_state_dict(torch.load(folder/"native.pt",weights_only=True,map_location=DEVICE)["model"])
                prediction=evaluate(games,detector[key],restored,held,folder,capture=True)
                dump(folder/"holdout.json",prediction)
                result["inputs"][key]=totals(prediction)|{"training_seconds":train_time,
                        "parameters":sum(p.numel() for p in model.parameters()),"device":str(next(model.parameters()).device)}
                writer.writerows([key,*item] for item in losses)
                file.flush()
        dump(out/"summary.json",result)
        print(json.dumps(result),flush=True)


def replay(checkpoint,output,batch):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    state=torch.load(checkpoint,map_location=DEVICE,weights_only=True)
    assert state["angles"]==ANGLES.tolist()
    model=head(state["seed"])
    model.load_state_dict(state["model"])
    vision=Vision(batch,state["input"])
    test=cases(TEST_SEED,("native_basic",),HOLDOUT_LAYOUTS,"native_holdout")
    with Batch(batch) as game:
        result=evaluate(game,vision,model,test,output,capture=True)
    dump(output/"summary.json",totals(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--seed",type=int,choices=RUN_SEEDS,default=RUN_SEEDS[0])
    parser.add_argument("--batch",type=int,choices=(4,8,16),default=4)
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    if args.checkpoint:
        replay(args.checkpoint,args.output,args.batch)
    else:
        run(args.output,args.seed,args.batch)
