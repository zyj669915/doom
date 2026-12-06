"""Full-CNS numerical isolation and a held-out turn-sign probe."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from settings import R5, R6_ROOT
from arena import Arena, cases, make_map
from backend import load_r5
from flycns.compiled import read_compiled
from flycns.dynamics.graded import GradedTorch
from flycns.dynamics.hybrid import HybridReference, HybridTorch, LIFParams, OwnSource, build_hybrid
from flycns.flyvis import load_ensemble
from flycns.optic_lobe import build_optic_lobe
from game_experiment import FrameEncoder
from train import dump


class GradedDouble(GradedTorch):
    def __init__(self,network,dt):
        super().__init__(network,dt,"cuda")
        put=lambda x:torch.as_tensor(np.asarray(x,dtype=np.float64),device="cuda")
        self.bias=put(network.bias)
        self.rate=put(1./np.maximum(np.asarray(network.time_const_s,dtype=np.float64),dt))
        self.weight=put(network.weight)

    def column_current(self,intensity):
        out=self.torch.zeros(self.net.n,dtype=self.torch.float64,device=self.device)
        frame=self.torch.as_tensor(np.asarray(intensity,dtype=np.float64),device=self.device)
        return out.index_add_(0,self.input_neuron,frame[self.input_column])

    def steady_state(self,t_pre_s,grey=.5,initial=None):
        if initial is None:
            return super().steady_state(t_pre_s,grey)
        state=self.torch.as_tensor(initial,device=self.device,dtype=self.torch.float64).clone()
        current=self.column_current(np.full(self.net.n_columns,grey))
        for _ in range(int(t_pre_s/self.dt)):
            state=self.step(state,current)
        return state


class HybridDouble(HybridTorch):
    def __init__(self,network):
        super().__init__(network,device="cuda")
        self.graded=GradedDouble(network.graded,self.dt_graded)
        self.source=OwnSource(self.graded)
        self.lif.weights=torch.as_tensor(network.lif_weights_mv,dtype=torch.float64,device="cuda")

    def _csr(self,rows,cols,values,shape):
        target=torch.as_tensor(rows,dtype=torch.long,device="cuda")
        source=torch.as_tensor(cols,dtype=torch.long,device="cuda")
        weights=torch.as_tensor(values,dtype=torch.float64,device="cuda")
        order=torch.argsort(target*shape[1]+source,stable=True)
        ptr=torch.zeros(shape[0]+1,dtype=torch.long,device="cuda")
        ptr[1:]=torch.cumsum(torch.bincount(target[order],minlength=shape[0]),0)
        return torch.sparse_csr_tensor(ptr,source[order],weights[order],size=shape)


def labels(graph,network):
    idx=network.spiking_neuron
    cell=np.asarray(graph.strings["type"])[graph["neuron_type"][idx]]
    sup=np.asarray(graph.strings["superclass"])[graph["neuron_superclass"][idx]]
    return {"VP":np.flatnonzero(np.char.startswith(sup,"visual_projection")),
            "DNa02":np.flatnonzero(np.char.startswith(cell,"DNa02")),
            "DNp20":np.flatnonzero(np.char.startswith(cell,"DNp20")),
            "DN":np.flatnonzero(np.char.startswith(sup,"descending_neuron")),
            "VNC":np.flatnonzero(sup=="vnc_motor")}


def events(result):
    step,unit=result.spikes.spike_times()
    return np.sort(step.astype(np.int64)*1_000_000+unit)


def difference(reference,other):
    x,y=events(reference),events(other)
    left,right=np.setdiff1d(x,y),np.setdiff1d(y,x)
    ex=np.sort(np.r_[left,right])
    return {"reference":len(x),"test":len(y),"reference_only":len(left),"test_only":len(right),
            "first_step":int(ex[0]//1_000_000) if len(ex) else None,
            "first_neuron":int(ex[0]%1_000_000) if len(ex) else None,
            "largest_recorded_voltage_diff_mV":float(np.max(np.abs(reference.spikes.traces_mv-other.spikes.traces_mv)))}


def collect_count(result,groups):
    steps,units=result.spikes.spike_times()
    limits=np.linspace(0,result.spikes.steps,5,dtype=int)
    all_counts=[]
    for lo,hi in zip(limits,limits[1:]):
        at=(steps>=lo)&(steps<hi)
        all_counts.append(np.bincount(units[at],minlength=result.spikes.n_neurons))
    activity=np.stack(all_counts)
    return {k:activity[:,gid].ravel() for k,gid in groups.items()}


def measurements(output):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    graph=read_compiled(R5/"compiled",verify=True)
    lobe=build_optic_lobe(graph,load_ensemble(),model=0)
    network=build_hybrid(graph,lobe,LIFParams(),bridge_gain_hz=100)
    _,_,directions,az,_,_=load_r5(R5)
    encoder=FrameEncoder(directions)
    groups=labels(graph,network)
    traces=np.unique(np.concatenate([ids[:24] for ids in groups.values()]))
    movie=np.asarray([np.where(az<=angle,1.,0.) for angle in np.linspace(-25,25,20)])
    with np.load(R6_ROOT/"runs/full_cuda_scored/stimuli.npz",allow_pickle=False) as r6:
        assert np.array_equal(movie,r6["moving_edge"])
    reference=HybridReference(network)
    t=time.perf_counter()
    cpu=reference.run(movie,seed=0,trace_spiking=traces)
    elapsed_cpu=time.perf_counter()-t
    del reference
    samples=[]
    base=cases(75500,("static",),20,"e2probe")
    angles=(-13,13,-20,20,-25,25,-16,16,-29,29,-23,23,-11,11,-18,18,-31,31,-15,15)
    for i,(case,angle) in enumerate(zip(base,angles)):
        chosen=replace(case,angle=angle,name=f"e2probe_{i:02d}")
        arena=Arena(chosen,make_map(chosen,output/"wads"),output,i)
        try:
            image=arena.frame()
            samples.append(encoder(image))
        finally:
            arena.close()
    samples=np.stack(samples)
    errors={}
    features={}
    np.savez_compressed(output/"stimuli.npz",moving_edge=movie,cases=samples,angles=angles)
    for precision in ("fp32","fp64"):
        datatype=torch.float32 if precision=="fp32" else torch.float64
        torch.set_default_dtype(datatype)
        try:
            sim=HybridTorch(network,device="cuda") if precision=="fp32" else HybridDouble(network)
            torch.cuda.synchronize()
            t=time.perf_counter()
            result=sim.run(movie,seed=0,trace_spiking=traces)
            torch.cuda.synchronize()
            errors[precision]=difference(cpu,result)|{"seconds":time.perf_counter()-t}
            print(precision,errors[precision],flush=True)
            np.savez_compressed(output/f"spikes_{precision}.npz",events=events(result),
                                trace=result.spikes.traces_mv,trace_units=traces)
            observed={name:[] for name in groups}
            for stimulus in samples:
                trial=sim.run(np.repeat(stimulus[None],20,axis=0),seed=0)
                for name,value in collect_count(trial,groups).items():
                    observed[name].append(value)
            features[precision]={k:np.stack(v) for k,v in observed.items()}
            del sim
        finally:
            torch.set_default_dtype(torch.float32)
    np.savez_compressed(output/"action_readouts.npz",**{
        f"{precision}_{group}":value for precision,bank in features.items() for group,value in bank.items()})
    np.savez_compressed(output/"spikes_cpu.npz",events=events(cpu),trace=cpu.spikes.traces_mv,trace_units=traces)
    target=np.sign(angles)
    split=10
    summary={}
    for name in groups:
        original=features["fp64"][name].astype(float)
        a,b=original[:split][target[:split]>0],original[:split][target[:split]<0]
        a,b=a.mean(0),b.mean(0)
        def decode(array):
            prediction=np.sign((array[split:]-(a+b)/2)@(a-b))
            return prediction.astype(int)
        double=decode(original)
        single=decode(features["fp32"][name])
        summary[name]={"units":len(groups[name]),"test_n":len(target)-split,
                       "test_fp64":int(np.count_nonzero(double==target[split:])),
                       "test_fp32":int(np.count_nonzero(single==target[split:])),
                       "ties":int((double==0).sum()),"action_disagreement":int((double!=single).sum()),
                       "test_spikes":int(original[split:].sum()),"guess_balanced_accuracy":.5}
    dump(output/"report.json",{"cpu_seconds":elapsed_cpu,"parity":errors,"readouts":summary,
                               "endpoint":"single-turn direction proxy from real arena frames, held out",
                               "fp64_device":"cuda:0","targets_only_for_scoring":True})


if __name__=="__main__":
    measurements(Path(sys.argv[1]))
