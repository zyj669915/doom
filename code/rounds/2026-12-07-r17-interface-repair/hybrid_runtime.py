"""Opt-in R18 experimental T4/T5 replacement for actual closed-loop comparison.

Not the production default. Same named decoder, graph, output interface and
R8 colour path; graded lobe state persists separately. Graded input is a
blue-green brightness proxy. Unobserved directions get neutral luminance.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import NamedRuntime,VISUAL_BASELINE,NEURAL_SUBSTEPS
from colour_controller import read_graph,DEFAULT_ROOT
import named


class GradedT4T5Runtime:
    def __init__(self,net,mode='biological'):
        self.base=NamedRuntime(net,mode);self.net=net;self.mode=mode
        arr,man=read_graph(DEFAULT_ROOT);types=np.asarray(man['strings']['type'])[arr['neuron_type']]
        target=[f'T{k}{q}' for k in (4,5) for q in 'abcd']
        with np.load(DEFAULT_ROOT/'optic_lobe_r5_net.npz',allow_pickle=True) as z:
            self.bias=z['bias'].astype(np.float32);n=len(self.bias);self.rate=(.005/z['tau'].astype(np.float32))[:,None]
            self.W=csr_matrix((z['weight'].astype(np.float32),(z['target'],z['source'])),shape=(n,n))
            self.inputs=z['input_neuron'];self.cols=z['input_column'];neurons=z['neuron'];classes=z['classes'][z['unit_class']]
        self.gidx=np.flatnonzero(np.isin(classes,target)&(neurons>=0));self.ridx=neurons[self.gidx]
        if len(np.unique(self.ridx))!=len(self.ridx) or not np.array_equal(types[self.ridx].astype(str),classes[self.gidx].astype(str)):raise RuntimeError('T4/T5 identity mismatch')
        audit=json.loads((HERE/'r18_hybrid_direction.json').read_text(encoding='utf-8'))
        if len(self.ridx)!=audit['replaced_real_cells']:raise RuntimeError('T4/T5 audit mismatch')
        self.scale=float(audit['transfer_scale']);ncols=len(net.directions)
        self.grey=self.bias[:,None].copy();gray=np.full((1,ncols),.5,np.float32)
        for _ in range(20):self.grey=self._advance(self.grey,gray)
        self.grey_output=np.maximum(self.grey[self.gidx],0);self.reset()

    def _advance(self,h,frames):
        current=np.zeros_like(h);np.add.at(current,self.inputs,frames[:,self.cols].T)
        for _ in range(10):h=h+self.rate*(-h+self.bias[:,None]+self.W@np.maximum(h,0)+current)
        if not np.isfinite(h).all():raise RuntimeError('Experimental graded state invalid')
        return h

    def reset(self):
        self.base.reset();self.g=self.grey.copy();self.neutral_g=self.grey.copy()
    @property
    def state(self):return self.base.state

    def step(self,rgb,visible,connected=True,blank=False):
        rgb=np.asarray(rgb,np.float32);mask=np.asarray(visible,bool)
        if rgb.ndim==2:rgb=rgb[None];mask=mask[None] if mask.ndim==1 else mask
        if rgb.shape!=(1,len(self.net.directions),3) or mask.shape!=rgb.shape[:2]:raise ValueError('Expected one real camera and matching mask')
        if blank:mask=np.zeros_like(mask)
        # Same contrast transfer as the direction diagnostic for grayscale.
        lum=.65*rgb[:,:,1]+.35*rgb[:,:,2]
        frame=np.where(mask,np.clip(.5+lum-VISUAL_BASELINE,0,1),.5).astype(np.float32)
        self.g=self._advance(self.g,frame)
        # A neutral companion evolves from the same initial state/time. This
        # cancels residual relaxation of the archived graded working point;
        # no scene-dependent subtraction or fitted motor direction is used.
        self.neutral_g=self._advance(self.neutral_g,np.full_like(frame,.5))
        proxy=np.clip((np.maximum(self.g[self.gidx],0)-np.maximum(self.neutral_g[self.gidx],0))*self.scale,-1,1)
        if blank:proxy.fill(0)
        h=self.base.state;drive=self.net.drive(rgb,visible=mask)
        for _ in range(NEURAL_SUBSTEPS):
            h[self.ridx]=proxy
            z=self.net.W@h if connected else np.zeros_like(h)
            h=(1-self.net.alpha)*h+self.net.alpha*np.tanh(z+drive)
            h[self.ridx]=proxy
        self.base.state=h
        return self.base.decoder.decode(named.group_scores(h,self.base.indices))

    action=staticmethod(NamedRuntime.action)
