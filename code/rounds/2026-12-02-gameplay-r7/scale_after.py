"""Admit a matched late 50k continuation using measured compact-IPC throughput."""
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import time

from settings import HERE, P, ROOT


def run(raw):
    assert (raw/"matrix_summary.json").is_file()
    assert (raw/"compact_transport_enabled.json").is_file()
    rate={}
    for folder in sorted(raw.glob("official_fit_*")):
        if not folder.is_dir() or not (folder/"training.json").is_file():
            continue
        marker=raw/(folder.name+"_resources.jsonl")
        launch=[json.loads(line) for line in marker.read_text().splitlines()]
        started=next(row for row in launch if row["event"]=="start")
        if "fast_transport.py" not in started["command"]:
            continue
        with (folder/"learning_curve.csv").open(newline="") as file:
            measures=[float(row["env_steps_per_sec"]) for row in csv.DictReader(file)]
        kind=folder.name.removeprefix("official_fit_").rsplit("_",1)[0]
        rate[kind]=median(measures[-8:])
    kinds=["neural","photo","shuffle","rewire","simple"]
    family=([rate[kind] for kind in ("neural","shuffle","rewire") if kind in rate],
            [rate[kind] for kind in ("photo","simple") if kind in rate])
    def throughput(kind):
        sample=family[0 if kind in ("neural","shuffle","rewire") else 1]
        return .76*min(sample) if sample else 0.
    def remaining():
        return float((raw/"deadline_epoch").read_text())-time.time()
    def group_fit(group):
        return group and all(throughput(k)>0 for k,_ in group) and (
            sum(40000/throughput(k)+95 for k,_ in group)+1120<remaining()
        )
    pairs=[(kind,seed) for kind in kinds for seed in P["training_seeds"]]
    missing=[(k,s) for k,s in pairs if not (raw/f"extended_{k}_{s}/stage_50000.json").is_file() and
             not (raw/f"extended_retry_{k}_{s}").exists() and
             (raw/f"official_fit_{k}_{s}/step_10000.pt").is_file()]
    reduced=[(kind,seed) for kind,seed in missing if kind in ("neural","photo")]
    if group_fit(missing):
        chosen=missing
    elif group_fit(reduced):
        chosen=reduced
    else:
        chosen=[]
    with (raw/"late_scale_plan.json").open("x",encoding="utf-8") as log:
        json.dump({"selected":chosen,"source_rates":rate,"remaining":remaining(),
                   "no_test_score_used":True},log,indent=2)
    print("late extension based on transport",chosen,rate,flush=True)
    for kind,seed in chosen:
        if remaining()<1000+40000/throughput(kind):
            break
        prior=raw/f"official_fit_{kind}_{seed}/step_10000.pt"
        tag=f"extended_{kind}_{seed}"
        if (raw/tag).exists():
            tag=f"extended_retry_{kind}_{seed}"
        result=subprocess.run(["bash","stage.sh",tag,str(int(40000/throughput(kind)*1.5+160)),
                               "train.py","fit",str(raw/tag),"--steps","50000","--resume",str(prior),
                               "--seed",str(seed),"--input",kind],cwd=HERE)
        if result.returncode==75:
            raise SystemExit("resource guard stopped the optional stage")
        if result.returncode!=0:
            print(tag,"failed",result.returncode,flush=True)
            continue
        print(tag,"completed",flush=True)
        folder=raw/f"late_final_{kind}_{seed}"
        verify=subprocess.run(["bash","stage.sh",folder.name,"250","train.py","evaluate",str(folder),
                               "--split","test","--input",kind,"--seed",str(seed),
                               "--model",str(raw/tag/"step_50000.pt")],cwd=HERE)
        if verify.returncode==75:
            raise SystemExit("resource guard stopped the optional evaluation")


if __name__=="__main__":
    run(ROOT/"runs")
