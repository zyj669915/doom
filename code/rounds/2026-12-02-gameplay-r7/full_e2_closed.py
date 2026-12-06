"""Small closed-loop turn-only check using actual coupled CNS spike counts."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from settings import R5
from arena import Arena, cases, make_map
from backend import load_r5
from flycns.compiled import read_compiled
from flycns.dynamics.hybrid import HybridTorch, LIFParams, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from full_e2 import HybridDouble, labels
from game_experiment import FrameEncoder
from train import dump


class LiveE2:
    def __init__(self,net,sim,gray):
        self.net,self.sim,self.gray=net,sim,gray
        self.reset()

    def reset(self):
        sim=self.sim
        self.graded=self.gray.clone()
        self.baseline=sim._relu(self.gray)
        self.lif=sim.lif.start(seed=0)
        self.rate=sim._zeros(self.net.n_spiking)

    def observe(self,frame,units):
        sim=self.sim
        activity=torch.zeros((4,self.net.n_spiking),device="cuda")
        for f in range(20):
            feedback=sim._feedback(self.rate)/self.net.bridge_gain_hz
            self.graded=sim.source.step(self.graded,frame,feedback)
            g=sim._bridge(sim._relu(self.graded)-self.baseline)*sim.dt_lif_s
            journal=activity[f//5]
            for _ in range(sim.steps_per_graded):
                fired=sim.lif.advance(self.lif,g)
                self.lif.spikes.pop()
                self.rate=sim._add_spikes(self.rate*sim.decay,fired,1./sim.tau_filter_s)
                journal[fired]+=1
        return activity[:,units].reshape(-1)


def run(output,evidence):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    graph=read_compiled(R5/"compiled",verify=True)
    neck=build_hybrid(graph,build_optic_lobe(graph,load_ensemble(),model=0),LIFParams(),bridge_gain_hz=100)
    groups=labels(graph,neck)
    _,_,eyes,_,_,_=load_r5(R5)
    encoder=FrameEncoder(eyes)
    bank=cases(75880,("static",),4,"closed")
    bank=[replace(c,angle=angle) for c,angle in zip(bank,(-15,15,-24,24))]
    wads={c.name:make_map(c,output/"wads") for c in bank}
    measurements={}
    with np.load(evidence/"action_readouts.npz",allow_pickle=False) as data:
        for precision in ("fp32","fp64"):
            dtype=torch.float32 if precision=="fp32" else torch.float64
            torch.set_default_dtype(dtype)
            try:
                sim=HybridTorch(neck,device="cuda") if precision=="fp32" else HybridDouble(neck)
                brain=LiveE2(neck,sim,sim.source.grey(1.,.5))
                for population in ("VP","DN","VNC"):
                    earlier=data[f"fp64_{population}"][:10].astype(float)
                    a,b=earlier[1::2].mean(0),earlier[::2].mean(0)
                    mean=torch.as_tensor((a+b)/2,device="cuda",dtype=dtype)
                    weights=torch.as_tensor(a-b,device="cuda",dtype=dtype)
                    scale=(.5*torch.dot(weights,weights)).clamp_min(1e-8)
                    cells=torch.as_tensor(groups[population],device="cuda")
                    outcomes=[]
                    for j,case in enumerate(bank):
                        arena=Arena(case,wads[case.name],output,j)
                        try:
                            brain.reset()
                            initial=float(arena.previous["error_deg"])
                            traj=[]
                            for index in range(12):
                                signal=brain.observe(encoder(arena.frame()),cells)
                                confidence=torch.dot(signal-mean,weights)/scale
                                turn=float((-3.2*confidence).clamp(-5,5))
                                _,_,done,post=arena.step((turn,0.,0.,0.))
                                traj.append([turn,post["error_deg"],float(confidence)])
                                if done:
                                    break
                            end=abs(traj[-1][1])
                            stable=len(traj)>=3 and all(abs(t[1])<=8.0 for t in traj[-3:])
                            outcomes.append({"episode":case.name,"angle":case.angle,"initial":initial,
                                             "final":end,"success":bool(end<=6 and stable),"trace":traj})
                        finally:
                            arena.close()
                    key=f"{precision}_{population}"
                    measurements[key]=outcomes
                    dump(output/f"{key}.json",outcomes)
                    print(key,sum(x["success"] for x in outcomes),flush=True)
            finally:
                torch.set_default_dtype(torch.float32)
    delta={}
    for population in ("VP","DN","VNC"):
        a,b=measurements[f"fp32_{population}"],measurements[f"fp64_{population}"]
        delta[population]={"success_fp32":sum(r["success"] for r in a),"success_fp64":sum(r["success"] for r in b),
                           "n":len(a),"max_action_delta":max(abs(x[0]-y[0]) for z,w in zip(a,b)
                               for x,y in zip(z["trace"],w["trace"]))}
    dump(output/"report.json",delta)


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))
