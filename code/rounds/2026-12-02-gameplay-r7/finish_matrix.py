"""Finish fixed evaluation of saved models after an optional extension was stopped."""
import json
import subprocess
import time

from settings import HERE,P,ROOT
from train import dump


def finish(raw):
    banks={}
    extended={}
    collected={}
    failures={}
    for seed in P["training_seeds"]:
        for kind in P["test_frozen_controls"]:
            root=raw/f"official_fit_{kind}_{seed}"
            if (root/"stage_10000.json").is_file():
                banks[kind,seed]=root
            else:
                failures[root.name]="formal stage did not reach a tested checkpoint"
            ext=raw/f"extended_{kind}_{seed}"
            if (ext/"stage_50000.json").is_file():
                extended[kind,seed]=ext
            elif ext.exists():
                failures[ext.name]="resource guard stopped the extension; partial raw evidence preserved"
    assert len(banks)==10

    def val(kind,seed,at,root,result):
        summary=json.loads(result.read_text())["all"]
        return {"kind":kind,"seed":seed,"steps":at,"success":summary["success"],"reward":summary["reward"],
                "model":str(root/f"step_{at}.pt")}

    options=[]
    for (kind,seed),folder in banks.items():
        if kind!="neural":
            continue
        for at in (0,2000,10000,50000):
            if at==50000 and (kind,seed) not in extended:
                continue
            model=extended[kind,seed] if at==50000 else folder
            summary=model/f"validation_{at}/summary.json"
            if seed==P["training_seeds"][0] and at<=2000:
                model=raw/"ppo_pilot"
                summary=raw/f"pilot_protected_validation/eval_step_{at}/summary.json"
            options.append(val(kind,seed,at,model,summary))
    candidate=max(options,key=lambda s:(s["success"],s["reward"],-s["steps"]))
    dump(raw/"selection_before_test.json",{"candidate":candidate,"validation":options,
          "criteria":"validation success, then shaped reward, then fewer steps",
          "reason":"extension admission halted by RAM; evaluate saved states"})

    def evaluate(stage,flags,limit=260):
        start=time.perf_counter()
        result=subprocess.run(["bash","stage.sh",stage,str(limit),"train.py","evaluate",
                               str(raw/stage),*flags],cwd=HERE)
        item={"phase":stage,"exit":result.returncode,"seconds":time.perf_counter()-start}
        print(item,flush=True)
        with (raw/"final_recovery_status.jsonl").open("a",encoding="utf-8") as output:
            output.write(json.dumps(item)+"\n")
        if result.returncode:
            failures[stage]=f"exit {result.returncode}"
        if result.returncode==75:
            raise SystemExit("resource guard stopped fixed evaluation")
        return result.returncode==0

    # First collect scores with bit-identical compact transport, then only sample media.
    for (kind,seed),root in banks.items():
        start=raw/"ppo_pilot" if kind=="neural" and seed==P["training_seeds"][0] else root
        settings=["--seed",str(seed),"--input",kind,"--split","test","--model",str(start/"step_0.pt"),
                  "--model",str(root/"step_10000.pt")]
        if (kind,seed) in extended:
            settings.extend(["--model",str(extended[kind,seed]/"step_50000.pt")])
        name=f"final_{kind}_{seed}"
        if evaluate(name,settings):
            collected[kind,seed]=name
    keep=["--input","neural","--seed",str(candidate["seed"]),"--split","test","--model",candidate["model"]]
    for mode in P["test_only_ablations"]:
        evaluate(f"ablation_{mode}",[*keep,"--ablation",mode])
    initial=raw/"ppo_pilot/step_0.pt" if candidate["seed"]==P["training_seeds"][0] else (
        raw/f"official_fit_neural_{candidate['seed']}/step_0.pt")
    subset=["--input","neural","--seed",str(candidate["seed"]),"--split","test","--capture",
            "--scenes","static,moving,active,barrier,corridor,native_basic"]
    evaluate("demo_before_after",[*subset,"--model",str(initial),"--model",candidate["model"]])
    dump(raw/"matrix_summary.json",{"base":[list(x) for x in banks],
                  "extended":[list(x) for x in extended],"final":[list(x) for x in collected],
                  "failed":failures,"remaining":float((raw/"deadline_epoch").read_text())-time.time()})


if __name__=="__main__":
    finish(ROOT/"runs")
