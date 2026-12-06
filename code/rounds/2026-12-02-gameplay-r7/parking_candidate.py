"""Fit and test a separate vision-only parking latch on fresh navigation layouts."""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

import arena
from arena import Arena,NAVIGATION,cases,make_map
from settings import P
from train import Head,dump
from vision import DEVICE,DIM,Vision,execute


def clearance(row,walls):
    return min(math.hypot(max(x0-row["x"],0,row["x"]-x1),max(y0-row["y"],0,row["y"]-y1))
               for x0,x1,y0,y1 in walls)


@torch.no_grad()
def sample(bank,where,vision,base,brake=None):
    observations,labels,results=[],[],[]
    for start in range(0,len(bank),4):
        layout=bank[start:start+4]
        env=[Arena(c,make_map(c,where/"wads"),where,i) for i,c in enumerate(layout)]
        frames={i:g.frame() for i,g in enumerate(env)}
        vision.reset(list(frames))
        latch=np.zeros(4,dtype=bool)
        ready=np.zeros(4,dtype=int)
        traces=[[] for _ in env]
        try:
            for _ in range(145):
                feat, prior=vision.step(frames)
                actions=execute(prior,base(feat)[0].argmax(1),feat)
                if brake is not None:
                    trigger=((brake(feat).flatten().sigmoid()>.73)&(feat[:,-5]<=0)
                             &(feat[:,-4].abs()>.5)).cpu().numpy()
                    ready=np.where(trigger,ready+1,0)
                    latch|=ready>=3
                    actions[latch]=0.
                for i,g in enumerate(env):
                    now=g.previous
                    if brake is None:
                        observations.append(feat[i].cpu().numpy())
                        labels.append(bool(g.crossed and now["range"] is not None
                                           and 60.<=now["range"]<=111.
                                           and clearance(now,layout[i].walls)>=24))
                    _,_,_,post=g.step(actions[i])
                    traces[i].append(post|{"action":actions[i].tolist(),"park_latch":bool(latch[i])})
                    if not post["engine_done"]:
                        frames[i]=g.frame()
        finally:
            for g in env:
                g.close()
        for case,trajectory in zip(layout,traces):
            final=trajectory[-8:]
            first=final[0]
            attained=any(r["success"] for r in trajectory)
            parked=attained and all(r["range"] is not None and r["range"]<=125
                        and abs(r["action"][1])+abs(r["action"][2])<1e-3
                        and math.hypot(r["x"]-first["x"],r["y"]-first["y"])<=5.
                        and not r["collision"] for r in final)
            parked &= min(clearance(r,case.walls) for r in trajectory)>=24
            results.append({"scene":case.name,"kind":case.kind,"reached":bool(attained),
                            "parked":bool(parked),"end_range":final[-1]["range"],"trace":trajectory})
    return observations,labels,results


def run(where,checkpoint):
    where.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(77702)
    arena.P=dict(P,episode_ticks=145)
    trained=torch.load(checkpoint,map_location=DEVICE,weights_only=True)
    model=Head()
    model.load_state_dict(trained["head"])
    vision=Vision(4,"neural")
    train=cases(97800,NAVIGATION,6,"park_development")
    test=cases(98100,NAVIGATION,4,"park_holdout")
    data,target,_=sample(train,where,vision,model)
    x=torch.as_tensor(np.stack(data),device=DEVICE)
    y=torch.as_tensor(target,device=DEVICE,dtype=torch.float32)
    assert y.sum().item()>20
    brake=nn.Sequential(nn.Linear(DIM,16),nn.Tanh(),nn.Linear(16,1)).to(DEVICE)
    opt=torch.optim.Adam(brake.parameters(),lr=.012)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=((1-y).sum()/y.sum()).clamp(1,9))
    for _ in range(20):
        for ind in torch.randperm(len(x),device=DEVICE).split(256):
            score=loss_fn(brake(x[ind]).flatten(),y[ind])
            opt.zero_grad(set_to_none=True)
            score.backward()
            opt.step()
    torch.save({"head":brake.state_dict(),"base_checkpoint":trained["steps"]},where/"parking.pt")
    _,_,before=sample(test,where,vision,model)
    _,_,after=sample(test,where,vision,model,brake)
    dump(where/"results.json",{"train_seeds":[c.seed for c in train],"test_seeds":[c.seed for c in test],
                               "train_positives":int(y.sum()),"before":before,"after":after})
    print("parked",sum(r["parked"] for r in before),sum(r["parked"] for r in after),"/",len(after),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
