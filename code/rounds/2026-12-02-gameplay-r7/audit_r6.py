"""Verify the R6 learned state, archived results, and data separation."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from settings import R6_ROOT
from game_experiment import P, static_layouts
from train_game import new_policy


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def run(output):
    base=R6_ROOT/"runs/gameplay_training"
    manifest=load(R6_ROOT/"diagnostics/2026-12-01-gpu-gameplay-r6/manifest.json")
    heads={}
    for label,steps in [("before",0),("intermediate",256),("after",512)]:
        name=f"neural_{label}.pt"
        path=base/name
        digest=sha(path)
        assert digest==manifest["review_assets"][f"checkpoints/{name}"]["sha256"]
        weights=torch.load(path,map_location="cuda",weights_only=True)
        assert weights["trained_environment_steps"]==steps
        model=new_policy(4)
        model.load_state_dict(weights["model"])
        adam=torch.optim.Adam(model.parameters(),lr=.015)
        adam.load_state_dict(weights["optimizer"])
        heads[label]={"sha256":digest,"steps":steps,"parameters":sum(x.numel() for x in model.parameters()),
                      "optimizer_updates":int(max((s["step"].item() for s in adam.state.values()),default=0)),
                      "device":str(next(model.parameters()).device)}
    cases=[[json.loads(row) for row in (base/f"neural_{label}.jsonl").read_text().splitlines()]
           for label in ("before","after","frozen")]
    assert [d["layout"] for d in cases[0]]==[d["layout"] for d in cases[1]]==[d["layout"] for d in cases[2]]
    assert all(len(d["rows"])==30 for bank in cases for d in bank)
    held={d["layout"]["seed"] for d in cases[0]}
    train_cases=[asdict(d) for d in static_layouts(P["training_seed"],16,"training")]
    train={d["seed"] for d in train_cases}
    def geometry(layout):
        return tuple(layout[k] for k in ("angle","width","background","contrast","yaw","target_x"))
    geometry_overlap={geometry(d) for d in train_cases} & {geometry(d["layout"]) for d in cases[0]}
    assert not geometry_overlap
    score=load(base/"neural.json")
    assert [sum(row["success"] for row in bank) for bank in cases]==[1,14,1]
    assert score["after"]==load(R6_ROOT/"runs/replay_saved/summary.json")
    output.write_text(json.dumps({"verified":True,"checkpoints":heads,"training_seeds":sorted(train),
                      "heldout_seeds":sorted(held),"overlapping_game_seeds":sorted(held & train),
                      "game_seed_overlap":len(held & train),"matching_layouts":len(geometry_overlap),
                      "same_cases_and_30_controls":True,
                      "success":[1,14,1],"reloaded_evaluation_equals_after":True},indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    run(parser.parse_args().output)
