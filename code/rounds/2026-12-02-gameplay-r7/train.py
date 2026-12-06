"""PPO residual policy with a matched neural interface and real ViZDoom rewards."""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from settings import P
from arena import Batch, COMBAT, NATIVE, NAVIGATION, TRACKING, cases, make_map
from game import write_gif
from vision import DEVICE, DIM, MOVES, Vision, execute

TRAIN_KINDS=(*COMBAT,*NAVIGATION,"native_basic","native_defend")
TEST_KINDS=(*COMBAT,*NAVIGATION,*TRACKING,*NATIVE)


def dump(path,payload):
    with path.open("x",encoding="utf-8") as file:
        json.dump(payload,file,allow_nan=False,indent=2)
        file.write("\n")


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(DIM,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh())
        self.policy=nn.Linear(48,len(MOVES))
        self.value=nn.Linear(48,1)
        nn.init.normal_(self.policy.weight,std=.007)
        nn.init.zeros_(self.policy.bias)
        with torch.no_grad():
            self.policy.bias[0]=1.15
        self.to(DEVICE)

    def forward(self,obs):
        value=self.body(obs)
        return self.policy(value),self.value(value).flatten()


def geometry(case):
    if case.kind in NATIVE:
        # Same installed native map by design; use independent procedural game seeds.
        return case.kind,case.seed
    center=round(case.y+(case.depth-case.x)*math.tan(math.radians(case.angle)))
    phase=case.seed%2 if case.kind in (*TRACKING,"moving") else 0
    return (case.kind,case.depth,center,case.width,case.shade,case.background,case.x,case.y,
            case.yaw,tuple(case.walls),phase)


def splits(seed):
    training=cases(seed,TRAIN_KINDS,7,"train")
    taken={geometry(case) for fixed in set(P["training_seeds"])|{seed}
           for case in cases(fixed,TRAIN_KINDS,7,"train")}
    result={"train":training}
    for name,count in [("validation",2),("test",4)]:
        candidates=cases(P[f"{name}_seed"],TEST_KINDS,45,name)
        chosen=[]
        for kind in TEST_KINDS:
            group=[]
            for case in candidates:
                if case.kind!=kind or geometry(case) in taken:
                    continue
                group.append(case)
                taken.add(geometry(case))
                if len(group)==count:
                    break
            assert len(group)==count,(name,kind)
            chosen.extend(group)
        result[name]=chosen
    a,b,c=({case.seed for case in result[key]} for key in ("train","validation","test"))
    assert not (a&b or a&c or b&c)
    return result


def maps_for(bank,where):
    return {c.name:make_map(c,where) for c in bank}


def open_lanes(games,vision,items,wads,workspace,tracking=False):
    vision.reset([lane for lane,_ in items])
    return games.call("open",[(lane,(case,wads[case.name],workspace,tracking and case.track))
                              for lane,case in items])


def summarize_episode(case,rows):
    f=rows[-1]
    result={"case":case.name,"kind":case.kind,"seed":case.seed,"success":bool(f["success"]),
            "episode_steps":len(rows),"reward":sum(r["reward"] for r in rows),
            "native_reward":sum(r["native_reward"] for r in rows),"kills":int(f["kills"]),
            "hits":int(f["hits"]),"shots":int(f["shots"]),"survived":not f["dead"],
            "hp":f["hp"],"collision_tics":sum(r["collision"] for r in rows),
            "distance":math.hypot(f["x"]-case.x,f["y"]-case.y),"end_range":f["range"],
            "hit_rate":f["hits"]/f["shots"] if f["shots"]>0 else None,"crossed":f["crossed"]}
    if case.track:
        visible=[r for r in rows if r["visible"] and r["error_deg"] is not None]
        errors=[abs(r["error_deg"]) for r in visible]
        stable=sum(x<=7 for x in errors)/max(1,len(errors))
        decoys=[r for r in rows if r["decoy_error"] is not None]
        wrong=sum(r["decoy_error"]<=6 and (not r["visible"] or abs(r["error_deg"])>9)
                  for r in decoys)/max(1,len(decoys))
        reacq=[]
        previous=False
        lost=False
        for i,r in enumerate(rows):
            if not r["visible"]:
                if previous:
                    lost=True
                continue
            previous=True
            if lost:
                for j in range(i,len(rows)-P["reacquisition_contiguous_tics"]+1):
                    segment=rows[j:j+P["reacquisition_contiguous_tics"]]
                    if all(x["visible"] and abs(x["error_deg"])<=7 for x in segment):
                        reacq.append(j-i)
                        break
                else:
                    reacq.append(None)
                lost=False
        error=float(np.mean(errors)) if errors else None
        result.update(visible_tics=len(visible),mean_track_error=error,stable_fraction=stable,
                      wrong_target_fraction=wrong,reacquisition=reacq,
                      success=bool(error is not None and error<=P["track_mean_deg"]
                                   and stable>=P["track_stable_fraction"]
                                   and wrong<=P["track_max_wrong_fraction"]))
    if case.kind in NAVIGATION:
        clearance=min(math.hypot(max(x0-r["x"],0,r["x"]-x1),max(y0-r["y"],0,r["y"]-y1))
                      for r in rows for x0,x1,y0,y1 in case.walls)
        result["min_wall_clearance"]=clearance
        result["success"] &= clearance >= P["avoidance_safe_clearance"] and not result["collision_tics"]
    return result


@torch.no_grad()
def evaluate(games,vision,policy,bank,where,tag,wads,ablation=None,capture=False):
    out=where/tag
    out.mkdir(exist_ok=False)
    result=[]
    recorded_kinds=set()
    with (out/"episodes.jsonl").open("x",encoding="utf-8") as log:
        for start in range(0,len(bank),vision.batch):
            selected=bank[start:start+vision.batch]
            frames=open_lanes(games,vision,list(enumerate(selected)),wads,where,tracking=True)
            active=set(frames)
            histories=[[] for _ in selected]
            demo={}
            if capture:
                for lane,case in enumerate(selected):
                    if case.kind not in recorded_kinds:
                        demo[lane]=[]
                        recorded_kinds.add(case.kind)
            for tick in range(P["episode_ticks"]):
                obs,base=vision.step(frames,ablation)
                action_idx=policy(obs)[0].argmax(1)
                actions=execute(base,action_idx,obs)
                features=obs[:,-12:].cpu().tolist()
                if tick%4==0:
                    for lane,media in demo.items():
                        if lane in frames:
                            media.append(frames[lane].copy())
                response=games.call("step",[(lane,actions[lane]) for lane in sorted(active)])
                frames={}
                for lane,(frame,reward,done,score) in response.items():
                    histories[lane].append(score | {"action":actions[lane].tolist(),
                                                    "sensory_summary":features[lane]})
                    if done:
                        active.remove(lane)
                    else:
                        frames[lane]=frame
                if not active:
                    break
            games.call("close",[(lane,None) for lane in range(len(selected))])
            for lane,(case,steps) in enumerate(zip(selected,histories)):
                record=summarize_episode(case,steps)
                result.append(record)
                log.write(json.dumps(record|{"trajectory":steps},allow_nan=False)+"\n")
                if lane in demo:
                    write_gif(out/f"{case.kind}.gif",demo[lane])
            log.flush()
    digest={}
    for name in (*dict.fromkeys(c.kind for c in bank),"all"):
        group=[r for r in result if name=="all" or r["kind"]==name]
        shots=sum(r["shots"] for r in group)
        hits=sum(r["hits"] for r in group)
        digest[name]={"n":len(group),"success":sum(r["success"] for r in group),
                      "reward":float(np.mean([r["reward"] for r in group])),
                      "native_reward":float(np.mean([r["native_reward"] for r in group])),
                      "survived":sum(r["survived"] for r in group),
                      "shots":shots,"hits":hits,"kill_total":sum(r["kills"] for r in group),
                      "collision_tics":sum(r["collision_tics"] for r in group),
                      "hit_rate":hits/shots if shots>0 else None}
    dump(out/"summary.json",digest)
    print(tag,digest["all"],flush=True)
    return digest


def save(path,head,optimizer,rng,steps,kind,seed):
    with path.open("xb") as file:
        torch.save({"head":head.state_dict(),"optimizer":optimizer.state_dict(),
                    "steps":steps,"kind":kind,"seed":seed,
                    "numpy_rng":rng.bit_generator.state,"torch_rng":torch.get_rng_state(),
                    "cuda_rng":torch.cuda.get_rng_state()},file)
    observed=torch.load(path,weights_only=True,map_location="cuda")
    assert observed["steps"]==steps
    assert all(torch.equal(value,observed["head"][key]) for key,value in head.state_dict().items())


def ppo_update(head,optimizer,rollout,next_obs):
    obs,actions,log_old,values,rewards,dones=map(torch.stack,zip(*rollout))
    with torch.no_grad():
        last_value=head(next_obs)[1]
        advantage=torch.zeros_like(rewards)
        next_advantage=torch.zeros_like(last_value)
        for t in range(len(rollout)-1,-1,-1):
            valid=1-dones[t]
            delta=rewards[t]+.985*valid*last_value-values[t]
            next_advantage=delta+.985*.94*valid*next_advantage
            advantage[t]=next_advantage
            last_value=values[t]
        returns=(advantage+values).flatten()
        advantage=advantage.flatten()
        advantage=(advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-8)
    obs=obs.flatten(0,1)
    actions,log_old=actions.flatten(),log_old.flatten()
    losses=[]
    for _ in range(4):
        for indices in torch.randperm(len(obs),device=DEVICE).split(128):
            logits,value=head(obs[indices])
            action=Categorical(logits=logits)
            log_new=action.log_prob(actions[indices])
            ratio=(log_new-log_old[indices]).exp()
            improvements=ratio*advantage[indices]
            clipped=ratio.clamp(.82,1.18)*advantage[indices]
            actor=-torch.minimum(improvements,clipped).mean()
            critic=nn.functional.smooth_l1_loss(value,returns[indices])
            ent=action.entropy().mean()
            loss=actor+.48*critic-.011*ent
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(),.55,error_if_nonfinite=True)
            optimizer.step()
            losses.append(torch.stack((loss.detach(),actor.detach(),critic.detach(),ent.detach(),
                                       (log_old[indices]-log_new.detach()).mean())))
    return torch.stack(losses).mean(0).tolist()


def fit(args,games,vision,head,bank,room,wads):
    rng=np.random.default_rng(args.seed)
    optimizer=torch.optim.Adam(head.parameters(),lr=.0007,eps=1e-5)
    begin=0
    if args.resume:
        last=torch.load(args.resume,weights_only=True,map_location="cuda")
        assert (last["kind"],last["seed"])==(args.input,args.seed)
        head.load_state_dict(last["head"])
        optimizer.load_state_dict(last["optimizer"])
        rng.bit_generator.state=last["numpy_rng"]
        torch.set_rng_state(last["torch_rng"].cpu())
        torch.cuda.set_rng_state(last["cuda_rng"].cpu())
        begin=last["steps"]
    else:
        save(room/"step_0.pt",head,optimizer,rng,0,args.input,args.seed)
        evaluate(games,vision,head,bank["validation"],room,"validation_0",wads)
    assert all(step>begin and step%vision.batch==0 for step in args.steps)
    training=bank["train"]
    lane_cases={}
    episode=[]
    totals=[]
    def restart(lanes):
        chosen=[(lane,training[int(rng.integers(len(training)))]) for lane in lanes]
        for lane,choice in chosen:
            lane_cases[lane]=choice
            episode[lane]=[]
        return open_lanes(games,vision,chosen,wads,room)
    episode=[[] for _ in range(vision.batch)]
    envsteps=begin
    began=time.perf_counter()
    training_seconds=0.
    fields=["env_steps","update","seconds","env_steps_per_sec","mean_step_reward","completed",
            "successes","kills","shots","hits","survived","collision_tics","loss","actor_loss",
            "critic_loss","entropy","approx_kl",*[f"action_{i}" for i in range(len(MOVES))]]
    with (room/"learning_curve.csv").open("x",newline="",encoding="utf-8") as curve, (
             room/"train_episodes.jsonl").open("x",encoding="utf-8") as elog:
        writer=csv.DictWriter(curve,fieldnames=fields,lineterminator="\n")
        writer.writeheader()
        update=0
        for stage in args.steps:
            start_stage=time.perf_counter()
            frames=restart(range(vision.batch))
            next_obs,base=vision.step(frames)
            while envsteps<stage:
                start_update=time.perf_counter()
                rollout=[]
                recent=[]
                counts=torch.zeros(len(MOVES),device=DEVICE)
                horizon=min(P["rollout_ticks"],(stage-envsteps)//vision.batch)
                for _ in range(horizon):
                    obs=next_obs
                    with torch.no_grad():
                        logits,value=head(obs)
                        dist=Categorical(logits=logits)
                        chosen=dist.sample()
                        logp=dist.log_prob(chosen)
                        counts+=torch.bincount(chosen,minlength=len(MOVES))
                        actions=execute(base,chosen,obs)
                    response=games.call("step",list(enumerate(actions)))
                    reward=[response[i][1] for i in range(vision.batch)]
                    done=[response[i][2] for i in range(vision.batch)]
                    rollout.append((obs,chosen,logp,value,torch.tensor(reward,device=DEVICE,dtype=torch.float32),
                                    torch.tensor(done,device=DEVICE,dtype=torch.float32)))
                    frames={}
                    reset=[]
                    for lane,(frame,_,final,score) in response.items():
                        episode[lane].append(score)
                        if final:
                            complete=summarize_episode(lane_cases[lane],episode[lane]) | {"env_steps":envsteps+vision.batch}
                            recent.append(complete)
                            elog.write(json.dumps(complete,allow_nan=False)+"\n")
                            reset.append(lane)
                        else:
                            frames[lane]=frame
                    if reset:
                        frames.update(restart(reset))
                    next_obs,base=vision.step(frames)
                    envsteps+=vision.batch
                stats=ppo_update(head,optimizer,rollout,next_obs)
                assert next(head.parameters()).grad.device==DEVICE
                torch.cuda.synchronize()
                seconds=time.perf_counter()-start_update
                update+=1
                writer.writerow({"env_steps":envsteps,"update":update,"seconds":seconds,
                                 "env_steps_per_sec":horizon*vision.batch/seconds,
                                 "mean_step_reward":float(torch.stack([r[4] for r in rollout]).mean()),
                                 "completed":len(recent),"successes":sum(x["success"] for x in recent),
                                 **{k:sum(x[k] for x in recent) for k in ("kills","shots","hits","survived","collision_tics")},
                                 **dict(zip(("loss","actor_loss","critic_loss","entropy","approx_kl"),stats)),
                                 **{f"action_{i}":count for i,count in enumerate(counts.int().tolist())}})
                curve.flush()
                elog.flush()
                print("stage",stage,"training",envsteps,"rate",round(horizon*vision.batch/seconds),flush=True)
            games.call("close",[(lane,None) for lane in range(vision.batch)])
            elapsed=time.perf_counter()-start_stage
            training_seconds+=elapsed
            save(room/f"step_{stage}.pt",head,optimizer,rng,stage,args.input,args.seed)
            summary=evaluate(games,vision,head,bank["validation"],room,f"validation_{stage}",wads)
            totals.append({"steps":stage,"training_seconds":elapsed,"throughput":(stage-begin)/elapsed,
                           "validation":summary["all"]})
            dump(room/f"stage_{stage}.json", totals[-1])
            begin=stage
    dump(room/"training.json",{"kind":args.input,"seed":args.seed,"trained_steps":envsteps,
                              "train_seconds":training_seconds,"total_seconds":time.perf_counter()-began,
                              "stages":totals,"device":str(next(head.parameters()).device),
                              "parameters":sum(p.numel() for p in head.parameters()),"batch":vision.batch})


def run(args):
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    start=time.perf_counter()
    bank=splits(args.seed)
    splits_file={key:[asdict(case) for case in values] for key,values in bank.items()}
    dump(args.output/"split.json",splits_file)
    vision=Vision(args.batch,args.input)
    if vision.topology:
        dump(args.output/"degree_topology.json", vision.topology)
    head=Head()
    if args.command=="fit":
        enabled=("train","validation")
    else:
        enabled=(args.split,)
    wads=maps_for([case for key in enabled for case in bank[key]],args.output/"wads")
    with Batch(args.batch) as games:
        if args.command=="fit":
            fit(args,games,vision,head,bank,args.output,wads)
        else:
            for checkpoint in args.model or [None]:
                if checkpoint:
                    state=torch.load(checkpoint,map_location="cuda",weights_only=True)
                    assert state["kind"]==args.input
                    head.load_state_dict(state["head"])
                name=f"eval_{checkpoint.stem}" if checkpoint else "eval_rule"
                chosen=bank[args.split]
                if args.scenes:
                    chosen=[case for case in chosen if case.kind in args.scenes.split(",")]
                evaluate(games,vision,head,chosen,args.output,name,wads,args.ablation,args.capture)
    print("total wall s",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["fit","evaluate"])
    parser.add_argument("output",type=Path)
    parser.add_argument("--input",choices=P["test_frozen_controls"],default="neural")
    parser.add_argument("--seed",type=int,default=P["training_seeds"][0])
    parser.add_argument("--batch",type=int,choices=[4,8,16],default=P["batch"])
    parser.add_argument("--steps",type=lambda s:[int(x) for x in s.split(",")],default=P["stages_per_seed_and_input"])
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--model",type=Path,action="append")
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    parser.add_argument("--scenes")
    parser.add_argument("--ablation",choices=P["test_only_ablations"])
    parser.add_argument("--capture",action="store_true")
    run(parser.parse_args())
