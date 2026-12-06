"""Run the closed R7 comparison under the global deadline and R6 guard."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from settings import HERE, P, ROOT


def main(args):
    raw=ROOT/"runs"
    order=[(kind,seed) for seed in P["training_seeds"] for kind in P["test_frozen_controls"]]
    basic={}
    extended={}
    failed={}
    timing={}
    status=raw/"official_matrix_status.jsonl"
    reserve=840

    def remaining():
        return float((raw/"deadline_epoch").read_text())-time.time()

    def log(record):
        with status.open("a",encoding="utf-8") as file:
            file.write(json.dumps(record,ensure_ascii=False)+"\n")
            file.flush()
        print(record,flush=True)

    def run(tag,limit,command,output,options):
        start=time.perf_counter()
        result=subprocess.run(["bash","stage.sh",tag,str(limit),"train.py",command,str(output),*options],cwd=HERE)
        log({"stage":tag,"exit":result.returncode,"seconds":time.perf_counter()-start,
             "time_left":remaining(),"output":output.name})
        if result.returncode==75:
            raise SystemExit("resource gate stopped the training matrix")
        return result.returncode

    source={path.name:hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(HERE.iterdir()) if path.suffix in (".py",".json",".sh")}
    (raw/"official_code_digests.json").write_text(json.dumps(source,indent=2),encoding="utf-8")
    pilot_validation=None
    if args.pilot:
        pilot_validation=raw/"pilot_protected_validation"
        flags=["--input","neural","--seed",str(P["training_seeds"][0]),"--split","validation",
               "--model",str(args.pilot/"step_0.pt"),"--model",str(args.pilot/"step_2000.pt")]
        if run("pilot_protected_validation",200,"evaluate",pilot_validation,flags):
            raise SystemExit("could not validate the pilot on the geometry-separated validation bank")

    for kind,seed in order:
        tag=f"official_fit_{kind}_{seed}"
        if remaining()<reserve:
            failed[tag]="wall reserve for final evaluation and delivery"
            continue
        root=raw/tag
        options=["--input",kind,"--seed",str(seed),"--steps","2000,10000"]
        if kind=="neural" and seed==P["training_seeds"][0] and args.pilot:
            options=["--input",kind,"--seed",str(seed),"--steps","10000",
                     "--resume",str(args.pilot/"step_2000.pt")]
        ret=run(tag,650,"fit",root,options)
        if ret==0:
            basic[(kind,seed)]=root
            timing[(kind,seed)]=json.loads((root/"stage_10000.json").read_text())["throughput"]
        else:
            failed[tag]=f"exit {ret}"

    def estimate(group):
        return sum(40000/timing[(kind,seed)] for kind,seed in group)*1.28+reserve+160

    common=[pair for pair in order if pair in basic]
    matched=[pair for pair in common if pair[0] in ("neural","photo")]
    if not args.no_extend and len(common)==len(order) and estimate(common)<remaining():
        selected=common
        why="all matched controls fit within the measured budget"
    elif not args.no_extend and len(matched)==4 and estimate(matched)<remaining():
        selected=matched
        why="paired neural and photoreceptor scale extension fits the measured budget"
    else:
        selected=[]
        why="remaining time does not support matched larger runs" if not args.no_extend else "extension disabled"
    log({"extension":[list(pair) for pair in selected],"reason":why,"time_left":remaining()})
    for kind,seed in selected:
        if remaining()<reserve+40000/timing[(kind,seed)]*1.12:
            failed[f"extended_{kind}_{seed}"]="insufficient measured time before delivery reserve"
            continue
        tag=f"extended_{kind}_{seed}"
        output=raw/tag
        options=["--input",kind,"--seed",str(seed),"--steps","50000","--resume",
                 str(basic[(kind,seed)]/"step_10000.pt")]
        ret=run(tag,int(40000/timing[(kind,seed)]*1.7+150),"fit",output,options)
        if ret==0:
            extended[(kind,seed)]=output
        else:
            failed[tag]=f"exit {ret}"

    # Select a packaged neural checkpoint on validation before opening the held-out test.
    def validation(kind,seed,steps,folder,evaluation=None):
        result_path=folder/f"validation_{steps}" if evaluation is None else evaluation/f"eval_step_{steps}"
        results=json.loads((result_path/"summary.json").read_text())["all"]
        return {"kind":kind,"seed":seed,"steps":steps,"success":results["success"],
                "reward":results["reward"],"model":str(folder/f"step_{steps}.pt")}

    choices=[]
    for pair,folder in basic.items():
        kind,seed=pair
        if kind!="neural":
            continue
        if args.pilot and seed==P["training_seeds"][0]:
            for at in (0,2000):
                choices.append(validation(kind,seed,at,args.pilot,pilot_validation))
        else:
            for at in (0,2000):
                choices.append(validation(kind,seed,at,folder))
        choices.append(validation(kind,seed,10000,folder))
        if pair in extended:
            choices.append(validation(kind,seed,50000,extended[pair]))
    champion=max(choices,key=lambda row:(row["success"],row["reward"],-row["steps"])) if choices else None
    (raw/"selection_before_test.json").write_text(json.dumps({"candidate":champion,"validation":choices,
                  "criteria":"validation success, then shaped reward, then fewer steps"},indent=2),encoding="utf-8")
    for (kind,seed),folder in basic.items():
        if remaining()<240:
            failed[f"final_{kind}_{seed}"]="wall before final test"
            continue
        initial=args.pilot if args.pilot and kind=="neural" and seed==P["training_seeds"][0] else folder
        args_list=["--input",kind,"--seed",str(seed),"--split","test",
                   "--model",str(initial/"step_0.pt"),"--model",str(folder/"step_10000.pt")]
        if (kind,seed) in extended:
            args_list.extend(["--model",str(extended[(kind,seed)]/"step_50000.pt")])
        if kind=="neural" and seed==P["training_seeds"][0]:
            args_list.append("--capture")
        test=f"final_{kind}_{seed}"
        result=run(test,240,"evaluate",raw/test,args_list)
        if result:
            failed[test]=f"exit {result}"
    if champion and remaining()>250:
        # Test-only replacements hold the learned head and its selected checkpoint fixed.
        for condition in P["test_only_ablations"]:
            tag=f"ablation_{condition}"
            result=run(tag,180,"evaluate",raw/tag,["--input","neural","--seed",str(champion["seed"]),
                "--split","test","--model",champion["model"],"--ablation",condition])
            if result:
                failed[tag]=f"exit {result}"
    if champion and remaining()>190:
        result=run("deployment",180,"evaluate",raw/"deployment",["--input","neural","--seed",str(champion["seed"]),
            "--split","test","--model",champion["model"],"--capture"])
        if result:
            failed["deployment"]=f"exit {result}"
    (raw/"matrix_summary.json").write_text(json.dumps({"base":[list(x) for x in basic],
                  "extended":[list(x) for x in extended],"failed":failed,
                  "remaining":remaining()},indent=2),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",type=Path)
    parser.add_argument("--no-extend",action="store_true")
    main(parser.parse_args())
