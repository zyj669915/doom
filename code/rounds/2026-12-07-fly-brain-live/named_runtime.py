"""Single named-only production path used by UI and acceptance experiments."""
from pathlib import Path
import json
import sys
import numpy as np
import named

R14=Path(__file__).resolve().parent.parent/'2026-12-06-doom-vision-r14'
sys.path.insert(0,str(R14))
from colour_controller import ColourConnectome,VISUAL_BASELINE,NEURAL_SUBSTEPS


class NamedRuntime:
    def __init__(self,net=None,mode='biological',calibration=None):
        self.net=net if net is not None else ColourConnectome(baseline=VISUAL_BASELINE)
        if self.net.stats.get('reference_srgb')!=VISUAL_BASELINE:
            raise RuntimeError('Named runtime must use the declared visual baseline')
        self.mode=mode;self.indices=named.resolve_mode(self.net,mode)
        if calibration is None:
            document=json.loads((named.HERE/'data'/'named_calibration_v2.json').read_text(encoding='utf-8'))
            if document['graph_manifest_sha256']!=self.net.stats['graph_manifest_sha256'] or document['baseline']!=VISUAL_BASELINE or document['substeps']!=NEURAL_SUBSTEPS:
                raise RuntimeError('Named calibration does not match current graph or visual parameters')
            calibration=document['modes'][mode]
        self.decoder=named.NamedDecoder(mode,calibration)
        self.reset()

    def reset(self):
        self.state=self.net.state(1);self.decoder.reset()

    def step(self,rgb,visible,connected=True,blank=False):
        rgb=np.asarray(rgb,np.float32);mask=np.asarray(visible,bool)
        if rgb.ndim==2:rgb=rgb[None];mask=mask[None] if mask.ndim==1 else mask
        if mask.shape!=rgb.shape[:2]:raise ValueError('Actual camera mask required')
        if blank:mask=np.zeros_like(mask)
        self.state=self.net.step_rgb(rgb,self.state,steps=NEURAL_SUBSTEPS,connected=connected,visible=mask)
        return self.decoder.decode(named.group_scores(self.state,self.indices))

    @staticmethod
    def action(command):
        return np.array([command['turn'],command['move'],float(command['attack'])])
