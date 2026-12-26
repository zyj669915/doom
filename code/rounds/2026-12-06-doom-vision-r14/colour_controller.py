"""RGB-only retinal interface to frozen MaleCNS R13 graph.

R8p receives blue-band and R8y green-band proxies; RGB has no UV or polarization
measurement, so R7 and ambiguous/dorsal-rim receptors receive no fabricated drive.
"""
from pathlib import Path
import sys
import numpy as np

R13=Path(__file__).resolve().parent.parent/'2026-12-06-connectome-rnn-r13'
sys.path.insert(0,str(R13))
from controller import Connectome,read_graph,DEFAULT_ROOT,fit_ridge


def linear_rgb(x):
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('RGB must be finite and normalized in [0,1]')
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


VISUAL_BASELINE=96/255
NEURAL_SUBSTEPS=5


class ColourConnectome(Connectome):
    def __init__(self,root=DEFAULT_ROOT,readout='vnc',baseline=VISUAL_BASELINE,colour=True):
        super().__init__(root,min_contacts=5,gain=.9,infer_all_lamina=True,readout=readout)
        a,m=read_graph(root);nt=np.asarray(m['strings']['type'])[a['neuron_type']]
        col=a['neuron_column'];self.colour=colour;self.baseline=np.float32(linear_rgb(baseline))
        self.blue=np.flatnonzero((nt=='R8p')&(col>=0));self.blue_col=col[self.blue]
        self.green=np.flatnonzero((nt=='R8y')&(col>=0));self.green_col=col[self.green]
        self.stats.update(R8p_blue=len(self.blue),R8y_green=len(self.green),colour=bool(colour),
                          R7_uv="undriven: RGB does not measure UV",reference_srgb=float(baseline))

    def drive(self,rgb,visible=None):
        rgb=np.asarray(rgb,dtype=np.float32)
        if rgb.ndim==2:rgb=rgb[None,:,:]
        if rgb.shape[1:]!=(len(self.directions),3):raise ValueError('Expected [batch, eye column, RGB]')
        if visible is None:
            visible=np.ones(rgb.shape[:2],dtype=bool)
        else:
            visible=np.asarray(visible,dtype=bool)
            if visible.ndim==1:visible=visible[None,:]
            if visible.shape!=rgb.shape[:2]:raise ValueError('Visibility mask must match [batch, eye column]')
        v=linear_rgb(rgb)
        # Approximate broad blue-green channel; not a measured fly spectrum.
        lum=.65*v[:,:,1]+.35*v[:,:,2]
        drive=np.zeros((self.n,len(rgb)),np.float32)
        drive[self.inputs]=np.where(visible[:,self.input_col].T,4*(lum[:,self.input_col].T-self.baseline),0.)
        if self.colour:
            drive[self.blue]=np.where(visible[:,self.blue_col].T,4*(v[:,self.blue_col,2].T-self.baseline),0.)
            drive[self.green]=np.where(visible[:,self.green_col].T,4*(v[:,self.green_col,1].T-self.baseline),0.)
        return drive

    def step_rgb(self,rgb,state,steps=5,connected=True,visible=None):
        drive=self.drive(rgb,visible=visible)
        for _ in range(steps):
            z=self.W@state if connected else np.zeros_like(state)
            state=(1-self.alpha)*state+self.alpha*np.tanh(z+drive)
        return state


def chromatic_probe(net):
    # Two physical RGB proxies with exactly equal L-drive but distinct B/G.
    def srgb(v): return np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)
    green=np.array([.2,.4,.1]);blue=np.array([.2,.1,(.65*.4+.35*.1-.65*.1)/.35])
    rgb=np.broadcast_to(srgb(np.stack([green,blue]))[:,None,:],(2,len(net.directions),3)).copy()
    d=net.drive(rgb)
    state=net.step_rgb(rgb,net.state(2),steps=10)
    return dict(lamina_drive_max_diff=float(np.max(abs(d[net.inputs,0]-d[net.inputs,1]))),
                r8_blue_drive_mean_diff=float(np.mean(abs(d[net.blue,0]-d[net.blue,1]))),
                r8_green_drive_mean_diff=float(np.mean(abs(d[net.green,0]-d[net.green,1]))),
                dn_state_l2=float(np.linalg.norm(state[net.dn,0]-state[net.dn,1])),
                vnc_state_l2=float(np.linalg.norm(state[net.motors,0]-state[net.motors,1])))
