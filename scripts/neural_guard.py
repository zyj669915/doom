"""Reject external recognition artifacts in brain-only experiments."""
import sys
from pathlib import Path
import numpy as np

def check(path):
    blocked={'tracker','track_contrast','roster_exam','roster_vision','train_uniform','track_exam'}
    found=blocked.intersection(k.rsplit('.',1)[-1] for k in sys.modules)
    if found:
        raise RuntimeError(f'External recognition or steering loaded: {found}')
    with np.load(Path(path),allow_pickle=False) as z:
        if set(z.files)!={'source','target','original','gain'}:
            raise ValueError('Only existing synaptic weights may be loaded')
        for key in ['source','target']:
            if z[key].dtype.kind not in 'iu' or np.any(z[key]<0):
                raise ValueError('Invalid neuron index')
        if not np.isfinite(z['original']).all() or not np.isfinite(z['gain']).all() or np.any(z['gain']<=0):
            raise ValueError('Invalid synaptic weights')
    # apply_checkpoint checks actual graph membership, sign and uniqueness.
