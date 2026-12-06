"""NumPy port of the authors' normalized autocorrelation score and phase readout."""
import numpy as np
from scipy.signal import correlate


def raw_score(activity,prominence=.05):
    x=np.round(np.asarray(activity,dtype=float),10).clip(-1.e6,1.e6)
    spread=float(np.ptp(x))
    if spread<=1.e-6 or len(x)<3:
        return 0.,0.
    x=2*(x-x.min())/spread-1
    corr=np.round(correlate(x,x,mode='full',method='fft'),10).clip(-1.e6,1.e6)
    norm=np.max(abs(corr))
    if norm>1.e-6:
        corr/=norm
    corr=corr[len(corr)//2:]
    indices=np.flatnonzero((corr[1:-1]>corr[:-2])&(corr[1:-1]>corr[2:]))+1
    if not len(indices):
        return 0.,0.
    left=np.minimum.accumulate(corr)
    right=np.minimum.accumulate(corr[::-1])[::-1]
    feature=corr[indices]-np.maximum(left[indices-1],right[indices+1])
    use=feature>=prominence
    if not np.any(use):
        return 0.,0.
    inds,peaks=indices[use],feature[use]
    return float(np.clip(np.round(min(corr[inds].max(),peaks.max()),10),0,1.e6)), float(np.clip(np.round(1./inds[np.argmax(peaks)],10),1.e-6,1.e6))


def score(activity,dt_s):
    raw,f=raw_score(activity)
    if raw<=1.e-6:
        return 0.,0.
    t=np.arange(len(activity),dtype=float)
    reference=max(raw_score(np.sin(2*np.pi*f*t))[0],raw_score(np.cos(2*np.pi*f*t))[0])
    normal=0. if reference<=1.e-6 else np.clip(np.round(raw/reference,6),0,1)
    return float(normal),float(f/dt_s)


def phase(traces,dt_s,freq,ref=0):
    if freq<=0:
        return [None]*traces.shape[1]
    carrier=np.exp(-2j*np.pi*freq*np.arange(len(traces))*dt_s)
    centered=traces-traces.mean(0)
    amplitude=carrier@centered
    values=np.angle(amplitude*np.conj(amplitude[ref]))*180/np.pi
    return [float(v) if abs(a)>1.e-7 and abs(amplitude[ref])>1.e-7 else None for v,a in zip(values,amplitude,strict=True)]
