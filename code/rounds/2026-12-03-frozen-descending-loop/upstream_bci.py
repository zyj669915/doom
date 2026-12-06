# Extracted unchanged from nftechie/doomfly 71ecf53d78eaffaf1a57ed7b0ccf5d458abc9f33, doom/engine.py.
# Full source SHA256 5fc0ce73c05a49ff58af01729a9169018080bb5b913cedb2268116a95c04aeb3
# See DOOMFLY_LICENSE.txt.
import math
import numpy as np


class NeuralControls:
    """Fixed public BCI calibration; no game state, reward, pixels or policy."""
    def __init__(self,readouts,mode='biological'):
        if mode not in ['biological','bci']:raise ValueError('Unknown neural decoder')
        self.mode=mode
        self.readouts=readouts;self.rates=np.zeros(len(readouts))
    def decode(self,counts,seconds):
        if seconds<=0:raise ValueError('Positive time required')
        raw=np.asarray([counts[r['index']]/seconds for r in self.readouts])
        self.rates=self.rates*math.exp(-seconds/.1)+raw*(1-math.exp(-seconds/.1))
        def rate(typ,side=None):
            return sum(float(x) for x,r in zip(self.rates,self.readouts) if r['type']==typ and (side is None or r['side']==side))
        # Degrees/tic and motion amplitude are joystick gains, not biology.
        turn=float(np.clip((rate('DNa02','R')-rate('DNa02','L'))*.06,-6,6))
        forward=float(np.clip((rate('DNp09')-rate('MDN'))*.3,-20,20))
        # Each actual MN9 spike holds the attack button for this control step;
        # no constant auto-fire, target detection, or attack based on reward.
        attack=any(counts[r['index']]>0 for r in self.readouts if r['type']=='MN9')
        if self.mode=='bci':
            # Experimental neural BCI. These gains are chosen joystick mappings,
            # not biological interpretations or a trained game policy.
            turn=float(np.clip((rate('DNp20','R')-rate('DNp20','L'))*.12,-6,6))
            forward=float(np.clip(rate('DNpe017')*.4,0,20))
            attack=any(counts[r['index']]>0 for r in self.readouts if r['type']=='DNpe017')
        return {'turn':turn,'forward':forward,'attack':bool(attack),'readouts':[
          {**r,'spikes':int(counts[r['index']]),'rate_hz':round(float(rate),3)} for r,rate in zip(self.readouts,self.rates)]}
