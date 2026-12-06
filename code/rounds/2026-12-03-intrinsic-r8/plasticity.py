"""Sparse reward-modulated eligibility, plus a read-only real-edge shadow probe."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch


class Overlay:
    def __init__(self, base, selected, *, device, lr=.018, decay=.75, lower=.8, upper=1.2):
        self.base = torch.as_tensor(base,dtype=torch.float64,device=device).clone()
        self.selected = torch.as_tensor(selected,dtype=torch.long,device=device).clone()
        if (len(self.selected)==0 or self.selected.unique().numel()!=len(self.selected) or
            self.selected.min()<0 or self.selected.max()>=len(self.base) or
            torch.any(self.base[self.selected]==0) or not torch.isfinite(self.base).all()):
            raise ValueError('invalid sparse edge selection')
        self.gain = torch.ones(len(self.selected),dtype=self.base.dtype,device=device)
        self.eligibility = torch.zeros_like(self.gain)
        self.lr,self.decay,self.lower,self.upper = lr,decay,lower,upper

    def effective(self):
        return self.base.index_copy(0,self.selected,self.base[self.selected]*self.gain)

    def trace(self, local):
        self.eligibility.mul_(self.decay).add_(local)

    def update(self, modulation):
        if not math.isfinite(modulation) or not torch.isfinite(self.eligibility).all():
            raise FloatingPointError('nonfinite reward modulation or eligibility')
        self.gain.add_(self.eligibility,alpha=self.lr*modulation).clamp_(self.lower,self.upper)

    def reset_trace(self):
        self.eligibility.zero_()

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data['base_sha256'])!=self.base_hash() or not np.array_equal(data['indices'],self.selected.cpu().numpy()):
                raise ValueError('checkpoint belongs to different base weights or indices')
            gain, trace = data['gain'], data['eligibility']
            if (gain.shape!=tuple(self.gain.shape) or trace.shape!=tuple(self.eligibility.shape) or
                np.any(gain<self.lower) or np.any(gain>self.upper) or not np.isfinite(trace).all() or
                not np.isfinite(gain).all()):
                raise ValueError('corrupt or out-of-bounds checkpoint')
            self.gain.copy_(torch.as_tensor(gain,device=self.base.device))
            self.eligibility.copy_(torch.as_tensor(trace,device=self.base.device))

    def base_hash(self):
        return hashlib.sha256(self.base.cpu().numpy().astype('<f8',copy=False).tobytes()).hexdigest()

    def save(self,path,**metadata):
        np.savez_compressed(path,base_sha256=self.base_hash(),indices=self.selected.cpu().numpy(),
                            gain=self.gain.cpu().numpy(),eligibility=self.eligibility.cpu().numpy(),
                            base_selected=self.base[self.selected].cpu().numpy(),
                            effective_selected=self.effective()[self.selected].cpu().numpy(),**metadata)


class SpikePairTrace:
    """Pair-order estimate between resolved bins, with no inferred timing within a bin."""
    def __init__(self, n, device, *, bin_ms=25., trace_ms=50., elig_ms=125.):
        self.pre = torch.zeros(n,dtype=torch.float64,device=device)
        self.post = torch.zeros_like(self.pre)
        self.elig = torch.zeros_like(self.pre)
        self.trace_decay = math.exp(-bin_ms/trace_ms)
        self.elig_decay = math.exp(-bin_ms/elig_ms)

    def step(self, pre, post):
        self.pre.mul_(self.trace_decay)
        self.post.mul_(self.trace_decay)
        local = self.pre*post-self.post*pre
        self.elig.mul_(self.elig_decay).add_(local)
        self.pre.add_(pre)
        self.post.add_(post)
        return self.elig


def micro(output):
    device = 'cuda'
    zero = torch.zeros(2,dtype=torch.float64,device=device)
    one = torch.ones_like(zero)
    pair = SpikePairTrace(2,device)
    pair.step(one,zero)
    causal = pair.step(zero,one).clone()
    late = pair.step(zero,zero).clone()
    reverse = SpikePairTrace(2,device)
    reverse.step(zero,one)
    anti = reverse.step(one,zero).clone()
    assert torch.all(causal>0) and torch.equal(causal,-anti) and torch.all(late<causal)
    base = (.4,-.7,.2)
    gains = {}
    for name,reward,trace in [('positive',1.,causal),('negative',-1.,causal),('zero',0.,causal),
                              ('late',1.,late),('early',1.,zero),('reverse',1.,anti)]:
        overlay = Overlay(base,[0,1],device=device)
        overlay.trace(trace)
        overlay.update(reward)
        gains[name] = overlay.gain.cpu().tolist()
        assert overlay.effective()[2]==base[2]
        assert torch.equal(overlay.effective().sign(),overlay.base.sign())
    assert gains['positive'][0]>gains['late'][0]>gains['zero'][0]==gains['early'][0]>gains['negative'][0]
    assert gains['negative']==gains['reverse']
    overlay.update(1.e7)
    assert torch.all(overlay.gain==overlay.lower)
    overlay.update(-1.e7)
    assert torch.all(overlay.gain==overlay.upper)
    checkpoint = output/'synthetic_overlay.npz'
    overlay.save(checkpoint)
    reload = Overlay(base,[0,1],device=device)
    reload.load(checkpoint)
    overlay.update(-.2)
    reload.update(-.2)
    assert torch.equal(overlay.effective(),reload.effective())
    payload = dict(verdict='PASS',device=device,tests=['reward sign','zero reward','trace decay',
                   'reward timing','reverse order','bounds','sign','non-target edge','checkpoint and resume'],
                   gains=gains,causal_trace=causal.cpu().tolist(),one_bin_later_trace=late.cpu().tolist())
    (output/'micro.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('micro',payload,flush=True)


def shadow(collection,output):
    from flycns.compiled import read_compiled
    from readout import data_from
    source = Path('/root/doom/diagnostics/2026-12-01-full-vision-r5/compiled')
    graph = read_compiled(source,verify=True)
    group = dict(np.load(collection/'groups.npz',allow_pickle=False))
    episodes = data_from(collection)
    body = group['body_ids']
    order = np.argsort(graph['neuron_body_id'])
    ids = order[np.searchsorted(graph['neuron_body_id'][order],body)]
    if not np.array_equal(graph['neuron_body_id'][ids],body):
        raise RuntimeError('bodyId mapping mismatch')
    inverse = np.full(graph.n_neurons,-1,dtype=np.int64)
    inverse[ids] = np.arange(len(ids))
    high_level = np.zeros(len(ids),dtype=bool)
    high_level[group['DN']] = True
    development = np.concatenate([e['counts'] for e in episodes['dev']],axis=0).sum((0,1))
    indptr,targets = graph['csr_indptr'],graph['csr_indices']
    count,sign = graph['csr_count'],graph['neuron_sign']
    pairs = []
    for j in group['VP']:
        if development[j]==0 or not sign[ids[j]]:
            continue
        sl = slice(indptr[ids[j]],indptr[ids[j]+1])
        positions = inverse[targets[sl]]
        match = (positions>=0)&high_level[positions]&(development[positions]>0)
        for k, contacts in zip(positions[match],count[sl][match],strict=True):
            pairs.append((int(j),int(k),int(contacts),int(sign[ids[j]]),float(contacts*np.sqrt(float(development[j])*float(development[k])))))
    pairs.sort(key=lambda x:(-x[4],x[0],x[1]))
    selected = np.asarray(pairs[:64])
    if not len(selected):
        raise RuntimeError('no active annotated VP→DN edge in R8 development trajectories')
    pre,post = selected[:,:2].T.astype(int)
    np.savez_compressed(output/'shadow_edges.npz',pre_body=body[pre],post_body=body[post],
                        synapse_count=selected[:,2].astype(int),transmitter_sign=selected[:,3].astype(int),
                        base_weight_mv=selected[:,2]*selected[:,3]*.275)
    max_abs, nonzero_bins, all_traces, all_rewards, names = 0.,0,[],[],[]
    for episode in episodes['offline_test']:
        trace = SpikePairTrace(len(pre),'cuda')
        all_counts = torch.as_tensor(episode['counts'].astype(float),device='cuda')
        journal = []
        rewards = []
        for i,row in enumerate(episode['rows']):
            current = all_counts[i]
            steps = [trace.step(window[pre],window[post]).clone() for window in current]
            journal.append(torch.stack(steps).cpu().numpy())
            rewards.append(row['reward'])
        v = np.asarray(journal)
        max_abs = max(max_abs,float(abs(v).max()))
        nonzero_bins += int(np.count_nonzero(np.any(v!=0,axis=2)))
        all_traces.append(v)
        all_rewards.append(rewards)
        names.append(episode['case']['name'])
    np.savez_compressed(output/'shadow_traces.npz',eligibility=all_traces,reward=all_rewards,episode=names,
                        hypothetical_delta=.018*np.asarray(all_rewards)[...,None]*np.asarray(all_traces)[:,:,3,:])
    result = dict(verdict='PASS' if nonzero_bins else 'FAIL',selected=len(pre),state='read-only',
                  written_back_edges=0,max_abs_trace=max_abs,nonzero_bins=nonzero_bins,
                  temporal_resolution_ms=25,episodes=names)
    (output/'shadow.json').write_text(json.dumps(result,indent=2)+'\n')
    print('shadow',result,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=('micro','shadow'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--collection',type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.mode=='micro':
        micro(args.output)
    else:
        shadow(args.collection,args.output)
