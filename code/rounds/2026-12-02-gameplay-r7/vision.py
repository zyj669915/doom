"""Shared neural readout and control features on top of the unchanged R6 CUDA backend."""
from dataclasses import replace

import numpy as np
import torch

from settings import GRAY, P, R5
from backend import BatchedGraded, load_r5
from game_experiment import FrameEncoder

N_BIN = 17
DIM = N_BIN * 4 + 12
DEVICE = torch.device("cuda:0")
# Continuous controller plus discrete corrections. This menu is shared by all models.
MOVES = (
    (0.,0.,0.,0.),      # residual 0 is the frozen engineering policy
    (-3.,0.,0.,0.),
    (3.,0.,0.,0.),
    (0.,12.,0.,0.),
    (0.,-24.,0.,0.),
    (0.,0.,-24.,0.),
    (0.,0.,24.,0.),
    (0.,0.,0.,1.),
    (0.,0.,0.,-1.),
)


class Vision:
    def __init__(self,batch,kind):
        self.kind = kind
        self.batch = batch
        net,col,direction,az,el,_ = load_r5(R5)
        self.encode = FrameEncoder(direction)
        self.n = len(az)
        self.engine = None
        self.topology = None
        if kind in ("neural","shuffle","rewire","gray"):
            initial=np.load(GRAY)
            if kind=="rewire":
                rng=np.random.default_rng(P["topology_seed"])
                altered=rng.permutation(net.target)
                assert np.array_equal(np.bincount(altered,minlength=net.n),
                                      np.bincount(net.target,minlength=net.n))
                self.topology={
                    "seed":P["topology_seed"],"source_exact":True,"target_indegrees_exact":True,
                    "edges":len(altered),"changed_endpoints":int(np.count_nonzero(altered!=net.target)),
                    "self_edges_before":int(np.count_nonzero(net.target==net.source)),
                    "self_edges_after":int(np.count_nonzero(altered==net.source)),
                    "fixed_outgoing_weights_exact":True,"multigraph":True,
                }
                net=replace(net,target=altered)
                initial=None
            self.engine=BatchedGraded(net,col,az,batch,initial=initial)
            if kind=="rewire":
                self.topology["gray_max_abs"]=float(self.engine.gray.abs().max())
                self.topology["gray_finite"]=bool(torch.isfinite(self.engine.gray).all())
                if not self.topology["gray_finite"] or self.topology["gray_max_abs"] > 1e3:
                    raise ValueError(f"degree null lacks a finite usable gray state: {self.topology}")
        self.shuffle=torch.as_tensor(np.random.default_rng(P["shuffle_seed"]).permutation(len(az)),
                                     device=DEVICE)
        bins=np.clip(np.floor((az+42.5)/5).astype(int),0,N_BIN-1)
        usable=(np.abs(az)<=44) & (np.abs(el)<47)
        self.rows={}
        for name,eligible in [
            ("core",usable & (el>=-11) & (el<10)),
            ("outer",usable & ((el>16) | (el<-18))),
            ("all",usable),
        ]:
            positions=np.flatnonzero(eligible)
            index=torch.as_tensor(positions,device=DEVICE)
            bucketing=torch.as_tensor(bins[positions],device=DEVICE).expand(batch,-1)
            self.rows[name]=(index,bucketing)
        self.bins=torch.arange(-40.,41.,5.,device=DEVICE)
        self.old=torch.zeros((batch,N_BIN),device=DEVICE)
        self.simple=torch.zeros((batch,self.n),device=DEVICE)
        self.simple_neighbours=torch.as_tensor(
            np.argsort(-direction@direction.T,axis=1)[:,:3] if kind=="simple" else np.empty((0,3),dtype=int),
            device=DEVICE)
        self.memory=torch.zeros((batch,6),device=DEVICE)

    def reset(self,selected):
        if self.engine:
            self.engine.reset(selected)
        self.old[selected]=0
        self.simple[selected]=0
        self.memory[selected]=0

    def pool(self,columns,region):
        index,bins=self.rows[region]
        output=torch.zeros((self.batch,N_BIN),device=DEVICE)
        output.scatter_reduce_(1,bins,columns[:,index],reduce="amax",include_self=True)
        return output

    @torch.no_grad()
    def step(self,frames,ablation=None):
        intensity=np.full((self.batch,self.n),.5,dtype=np.float32)
        for lane,frame in frames.items():
            if frame is not None:
                intensity[lane]=self.encode(frame)
        light=torch.as_tensor(intensity,device=DEVICE)
        mode=ablation or self.kind
        if mode=="gray":
            light.fill_(.5)
        if self.engine is not None and mode!="photo":
            mean=self.engine.tic_mean(self.engine.current(light))
            drive=self.engine.columns(mean).T
            drive=drive.nan_to_num(nan=0.,posinf=0.,neginf=0.).clamp(-3,3)
        else:
            drive=light-.5
        if mode=="shuffle":
            drive=drive[:,self.shuffle]
        elif mode=="simple":
            filtered=drive[:,self.simple_neighbours].mean(dim=2)
            self.simple.lerp_(filtered,.66)
            drive=self.simple
        # Using the same fixed projection and bounded scale for all five controls.
        positive=(drive-.013).clamp(0,.8)
        core=self.pool(positive,"core")
        outer=self.pool(positive,"outer")
        wide=self.pool(positive,"all")
        core=torch.maximum(core,.48*wide)
        response=(core-.52*outer).clamp_min(0)
        # Suppress constant backgrounds. Narrow, vertically localized peaks survive.
        response=(response-.30*torch.median(response,dim=1,keepdim=True).values).clamp_min(0)
        memory=self.memory
        previous=memory[:,0,None]
        continuity=torch.exp(-((self.bins[None]-previous)/14.)**2)
        continuity=torch.where(memory[:,1,None]>.024,.28+.72*continuity,1.)
        rank=response*continuity*(1.-.18*self.bins.abs()[None]/40.)
        index=rank.argmax(1)
        peaks=self.bins[index]
        near=(self.bins[None]-peaks[:,None]).abs()<=12.5
        weight=near*response
        sum_weight=weight.sum(1).clamp_min(1e-8)
        bearing=(weight*self.bins[None]).sum(1)/sum_weight
        spread=(((bearing[:,None]-self.bins)**2*weight).sum(1)/sum_weight).sqrt()
        confidence=rank.gather(1,index[:,None]).flatten()
        bearing=torch.where(confidence>.018,bearing,previous.flatten()*.84)
        front=outer[:,7:10].mean(1)
        wing_left=outer[:,10:15].mean(1)
        wing_right=outer[:,2:7].mean(1)
        max_outer=outer.max(1).values
        broad=(outer[:,6:11]>.032).sum(1)
        wall=(front>.032)&(broad>=2)&(max_outer>.05)
        short_target=(confidence>.05)&(spread>5.8)&(front<.8*core[:,7:10].mean(1))
        unseen=memory[:,5]
        unseen=torch.where(confidence>.023,0.,unseen+1.)
        turn=(-.68*bearing).clamp(-6,6)
        hunt=torch.where((unseen.int()//13)%2==0,-4.,4.)
        turn=torch.where(unseen>=5,hunt,turn)
        forward=torch.where((confidence>.022)&(bearing.abs()<9)&(~short_target),21.,0.)
        fire=((confidence>.034)&(bearing.abs()<2.9)&(memory[:,1]>.025)&~wall).float()
        evade=memory[:,2]
        side=memory[:,3]
        cool=memory[:,4]
        trigger=wall&(evade<=0)&(cool<=0)&((confidence<.15)|(front>.09))
        chosen=torch.where(wing_left<=wing_right,-1.,1.)
        side=torch.where(trigger,chosen,side)
        # Tight passages need a shorter side-step than a broad centered barrier.
        centered=(wing_left-wing_right).abs()<.014
        evade=torch.where(trigger,torch.where(centered,50.,46.),evade)
        lateral=evade>36
        bypass=(evade>0)&~lateral
        turn=torch.where(evade>0,0.,turn)
        forward=torch.where((evade>0)|wall,0.,forward)
        forward=torch.where(bypass,24.,forward)
        strafe=torch.where(lateral,side*22.,0.)
        fire=torch.where(evade>0,0.,fire)
        cool=torch.where(evade==1,18.,(cool-1).clamp_min(0))
        aux=torch.stack((bearing/40,spread/15,confidence*3,front*3,wing_left*3,wing_right*3,
                         max_outer*3,evade/50,side,cool/18,unseen.clamp_max(30)/30,
                         memory[:,1]*3),dim=1)
        negative=self.pool((-drive-.025).clamp(0,.6),"core")
        features=torch.cat((core*3,outer*3,(core-self.old)*3,negative*3,aux),dim=1)
        self.old.copy_(core)
        memory[:,0],memory[:,1],memory[:,2],memory[:,3],memory[:,4],memory[:,5]=(
            bearing,confidence,(evade-1).clamp_min(0),side,cool,unseen)
        return features,torch.stack((turn,forward,strafe,fire),dim=1)


def execute(base,index,features):
    delta=torch.as_tensor(MOVES,device=base.device)[index]
    proposed=base+delta
    lower=base.new_tensor([-6,-24,-24,0])
    upper=base.new_tensor([6,24,24,1])
    action=torch.minimum(upper,torch.maximum(proposed,lower))
    can_fire=(features[:,-10]>.055)&(features[:,-12].abs()<.43)&(features[:,-5]<=0)
    action[:,3]*=can_fire
    return action.cpu().numpy()
