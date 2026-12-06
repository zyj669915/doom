"""Observe voluntary stopping after obstacle traversal, without a goal cutoff."""
import json
import math
from pathlib import Path
import sys

import torch

import arena
from arena import Arena,NAVIGATION,cases,make_map
from settings import P
from train import Head,dump
from vision import DEVICE,Vision,execute


@torch.no_grad()
def run(output,checkpoint):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    # The scoring episode keeps running after first arrival. The controller is unchanged.
    arena.P = dict(P,episode_ticks=145)
    params=torch.load(checkpoint,weights_only=True,map_location=DEVICE)
    assert params["kind"]=="neural"
    policy=Head()
    policy.load_state_dict(params["head"])
    vision=Vision(4,"neural")
    bank=cases(97000,NAVIGATION,4,"extended_stop")
    result=[]
    for start in (0,4):
        selected=bank[start:start+4]
        maps=[make_map(c,output/"wads") for c in selected]
        games=[Arena(c,d,output,i) for i,(c,d) in enumerate(zip(selected,maps))]
        traces=[[] for _ in selected]
        frames={i:g.frame() for i,g in enumerate(games)}
        vision.reset(list(frames))
        try:
            for j in range(145):
                obs,base=vision.step(frames)
                actions=execute(base,policy(obs)[0].argmax(1),obs)
                fresh={}
                for i in list(frames):
                    g=games[i]
                    _,_,_,score=g.step(actions[i])
                    traces[i].append(score|{"action":actions[i].tolist()})
                    if not score["engine_done"]:
                        fresh[i]=g.frame()
                frames=fresh
                if not frames:
                    break
        finally:
            for g in games:
                g.close()
        for case,rows in zip(selected,traces):
            reached=next((i for i,row in enumerate(rows) if row["success"]),None)
            settled=None
            if reached is not None:
                for j in range(reached,len(rows)-7):
                    block=rows[j:j+8]
                    first=block[0]
                    if all(r["range"] is not None and r["range"]<=P["avoidance_end_range"]
                            and abs(r["action"][1])+abs(r["action"][2])<1e-3
                            and math.hypot(r["x"]-first["x"],r["y"]-first["y"])<=5.
                            and not r["collision"] for r in block):
                        clearance=min(math.hypot(max(x0-r["x"],0,r["x"]-x1),
                                                  max(y0-r["y"],0,r["y"]-y1))
                                      for r in rows[:j+8] for x0,x1,y0,y1 in case.walls)
                        if clearance>=P["avoidance_safe_clearance"]:
                            settled=j+1
                            break
            result.append({"scene":case.name,"seed":case.seed,"kind":case.kind,"reached":reached is not None,
                           "stop_tic":settled,"stopped":settled is not None,"trajectory":rows})
    dump(output/"result.json",result)
    print(json.dumps([{k:v for k,v in row.items() if k!="trajectory"} for row in result]),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
