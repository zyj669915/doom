"""Render the retained PPO learning curve and fixed validation checkpoints."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report import measure, read
from settings import P


COLORS={"neural":"#0072b2","photo":"#d55e00","shuffle":"#6b63a6",
        "rewire":"#009e73","simple":"#3b3b3b"}


def plot(raw,curves,output):
    with curves.open(newline="",encoding="utf-8") as file:
        data=list(csv.DictReader(file))
    fig,(val,learn)=plt.subplots(2,1,figsize=(9.3,7.1),layout="constrained")
    for kind,color in COLORS.items():
        for ix,seed in enumerate(P["training_seeds"]):
            subset=[r for r in data if r["input"]==kind and int(r["seed"])==seed
                    and r["segment"]!="extended_interrupted"]
            subset.sort(key=lambda x:int(x["env_steps"]))
            if not subset:
                continue
            prefix=f"official_fit_{kind}_{seed}"
            initial=raw/prefix/"validation_0/summary.json"
            if kind=="neural" and ix==0:
                initial=raw/"pilot_protected_validation/eval_step_0/summary.json"
            before=read(initial)
            scores=[(0,before["all"])] if before else []
            for at in (2000,10000,50000):
                observed=measure(raw,kind,seed,at)
                if observed:
                    scores.append((at,observed[1]))
            line="-" if ix==0 else "--"
            label=kind if ix==0 else None
            if scores:
                val.plot([t for t,_ in scores],[100*s["success"]/s["n"] for _,s in scores],
                         linestyle=line,marker="o",markersize=3.2,color=color,label=label)
            reward=np.array([float(r["mean_step_reward"]) for r in subset])
            x=np.array([int(r["env_steps"]) for r in subset])
            smooth=np.empty_like(reward)
            smooth[0]=reward[0]
            for i in range(1,len(reward)):
                smooth[i]=.2*reward[i]+.8*smooth[i-1]
            learn.plot(x,smooth,linestyle=line,color=color,label=label,linewidth=1.35)
    val.set(ylabel="Validation success (%)",ylim=(-3,103))
    val.set_title("R7 ViZDoom PPO — fixed validation bank",loc="left",weight="bold")
    learn.set(xlabel="Cumulative game steps per seed and input",ylabel="Reward per training step")
    learn.set_title("Training reward (exponential smoothing, α = 0.20)",loc="left",weight="bold")
    for axis in (val,learn):
        axis.grid(axis="y",alpha=.24)
        axis.spines[["top","right"]].set_visible(False)
        axis.legend(loc="best",frameon=False,ncols=3)
    fig.savefig(output,dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for option in ("raw","curves","output"):
        parser.add_argument(option,type=Path)
    args=parser.parse_args()
    plot(args.raw,args.curves,args.output)
