"""Verify matched counts, native score bookkeeping, and the release holdout."""
import csv
import json
from pathlib import Path
import sys

import torch

from report import final_matrix, measure, records
from settings import P
from train import dump


def run(raw):
    expected=raw/"selection_before_test.json"
    selection=json.loads(expected.read_text(encoding="utf-8"))
    candidate=selection["candidate"]
    assert candidate is not None
    bank=None
    stats={}
    for subset in sorted([*raw.glob("final_*"),*raw.glob("late_final_*")]):
        if not subset.is_dir() or not (subset/"split.json").is_file():
            continue
        test=json.loads((subset/"split.json").read_text())["test"]
        if bank is None:
            bank=test
        assert test==bank
        for folder in sorted(subset.glob("eval_step_*")):
            log=folder/"episodes.jsonl"
            values=records(log)
            if not (folder/"summary.json").is_file():
                continue
            assert expected.stat().st_mtime_ns < log.stat().st_mtime_ns
            assert len(values)==len(bank)==60
            assert [r["seed"] for r in values]==[world["seed"] for world in bank]
            ammo_increases=0
            for episode in values:
                events=episode["trajectory"]
                ammo=[events[0]["ammo"]+events[0]["shots"]]+[r["ammo"] for r in events]
                observed=sum(max(0,a-b) for a,b in zip(ammo,ammo[1:]))
                if observed!=episode["shots"]:
                    ammo_increases+=1
            stats[f"{subset.name}/{folder.name}"]={"episodes":len(values),
                        "ammo_pickup_episodes":ammo_increases,
                        "success":sum(r["success"] for r in values)}
    matrix=final_matrix(raw)
    complete={}
    for name in P["test_frozen_controls"]:
        for seed in P["training_seeds"]:
            for phase in (2000,10000,50000):
                verified=measure(raw,name,seed,phase)
                if not verified:
                    continue
                if name=="neural" and seed==P["training_seeds"][0] and phase==2000:
                    folder=raw/"ppo_pilot"
                else:
                    folder=raw/(f"official_fit_{name}_{seed}" if phase<=10000 else f"extended_{name}_{seed}")
                    if phase==50000 and not (folder/"step_50000.pt").is_file():
                        folder=raw/f"extended_retry_{name}_{seed}"
                state=torch.load(folder/f"step_{phase}.pt",map_location="cpu",weights_only=True)
                assert state["steps"]==phase and state["kind"]==name and state["seed"]==seed
                assert "optimizer" in state and "cuda_rng" in state and "numpy_rng" in state
                with (folder/"learning_curve.csv").open(newline="") as file:
                    progress=[int(row["env_steps"]) for row in csv.DictReader(file)]
                assert phase in progress
                complete[f"{name}/{seed}/{phase}"]=True
    dump(raw/"evaluation_integrity.json",{"fixed_bank":True,"protected_test_n":len(bank or []),
         "complete_checkpoints":complete,"final_evaluations":stats,
         "matrix_cells":len(matrix),"selected_before_test":True})


if __name__=="__main__":
    run(Path(sys.argv[1]))
