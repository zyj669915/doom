"""Named-cell readout: the interface the upstream project already declares.

`manifest.json` ships a `readouts` block listing 14 individually identified
neurons and what each is supposed to do:

    biological-role comparison : DNa02 turn | DNp09, MDN motion | MN9 attack
    explicit visual-neuron BCI : DNp20 R-L turns | DNpe017 rate moves forward
                                 DNpe017 spikes press attack

Nothing here is invented. Every channel below is one of those declared cells,
looked up by body id, so each action can be traced back to an actual neuron.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1")
HERE=Path(__file__).resolve().parent

# These are the two distinct upstream mappings. The continuous RNN is not a
# spike simulator: h is an activation proxy, never a firing-rate claim.
MODE_SLOTS={
    'biological':{'left':('DNa02','L'),'right':('DNa02','R'),'forward':('DNp09',None),'back':('MDN',None),'attack':('MN9',None)},
    'bci':{'left':('DNp20','L'),'right':('DNp20','R'),'forward':('DNpe017',None),'attack':('DNpe017',None)},
}

def slot_specs(mode):
    labels={'left':'左转','right':'右转','forward':'前进','back':'后退','attack':'开火'}
    return [dict(key=k,label=labels[k],cell=typ,mode='bio' if mode=='biological' else 'BCI',**({'side':side} if side else {})) for k,(typ,side) in MODE_SLOTS[mode].items()]


def resolve_mode(net,mode,root=ROOT):
    """Resolve manifest body IDs against the graph actually being simulated."""
    if mode not in MODE_SLOTS:raise ValueError('Unknown named mode')
    data=json.loads((Path(root)/'manifest.json').read_text(encoding='utf-8'))
    ids=np.asarray(net.body_ids);lookup={int(b):i for i,b in enumerate(ids)}
    result={}
    for key,(typ,side) in MODE_SLOTS[mode].items():
        rows=[r for r in data['readouts'] if r['type']==typ and (side is None or r['side']==side)]
        if not rows:raise ValueError(f'No manifest cells for {key}/{typ}')
        result[key]=np.array([lookup[int(r['id'])] for r in rows],np.int64)
    return result


def group_scores(state,indices):
    """Sum the signed continuous states; raw group differences are preserved."""
    h=np.asarray(state)
    if h.ndim==2:
        if h.shape[1]!=1:raise ValueError('Decode one agent at a time')
        h=h[:,0]
    return {k:float(np.sum(h[v],dtype=np.float64)) for k,v in indices.items()}


class NamedDecoder:
    """Fixed, non-trained continuous-state interface. World turn >0 means left.

    Direction is differenced BEFORE final clipping. Speed and event scales are
    separate, calibrated without game action labels. The event is an explicit
    threshold-crossing proxy, not a biological spike or a learned game policy.
    """
    def __init__(self,mode,calibration):
        if mode not in MODE_SLOTS:raise ValueError('Unknown named mode')
        self.mode=mode;self.cal=dict(calibration)
        for k in ('turn_scale','move_scale','attack_threshold'):
            if not np.isfinite(self.cal[k]) or self.cal[k]<=0:raise ValueError(f'Invalid {k}')
        self.above=False

    def reset(self):self.above=False

    def decode(self,raw):
        if not all(np.isfinite(raw[k]) for k in MODE_SLOTS[self.mode]):raise ValueError('Non-finite named state')
        turn_raw=raw['right']-raw['left']
        move_raw=max(0.,raw['forward'])-(max(0.,raw['back']) if self.mode=='biological' else 0.)
        # Upstream R-L is right-positive; Arena uses left-positive yaw.
        turn=float(np.clip(-turn_raw/self.cal['turn_scale'],-1,1))
        move=float(np.clip(move_raw/self.cal['move_scale'],-1 if self.mode=='biological' else 0,1))
        above=raw['attack']>=self.cal['attack_threshold']
        attack=bool(above and not self.above);self.above=bool(above)
        return dict(turn=turn,move=move,attack=attack,raw_turn_right_positive=turn_raw,raw_move=move_raw,raw=dict(raw))


def load_decoder(mode,path=HERE/'data'/'named_calibration_v2.json'):
    document=json.loads(Path(path).read_text(encoding='utf-8'))
    return NamedDecoder(mode,document['modes'][mode])

# slot -> which declared cells feed it, and which mode the upstream file calls it
SLOTS = [
    dict(key="attack", label="开火", cell="MN9", mode="BCI"),
    dict(key="left", label="左转", cell="DNa02", mode="bio", side="L"),
    dict(key="right", label="右转", cell="DNa02", mode="bio", side="R"),
    dict(key="forward", label="前进", cell="DNpe017", mode="BCI"),
    dict(key="back", label="后退", cell="MDN", mode="bio"),
]

# cells drawn on the brain but not shown as action slots
EXTRA = ["DNp09", "DNp20"]


def read_declared(root=ROOT):
    """type -> [(graph index, side), ...] straight out of the manifest."""
    man = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for r in man.get("readouts", []):
        out.setdefault(r["type"], []).append((int(r["index"]), r["side"]))
    return out


def slot_indices(declared):
    """Resolve SLOTS to graph indices."""
    idx = {}
    for s in SLOTS:
        cells = declared.get(s["cell"], [])
        if "side" in s:
            cells = [(i, side) for i, side in cells if side == s["side"]]
        idx[s["key"]] = np.array([i for i, _ in cells], dtype=np.int64)
    return idx


def activity(state, idx):
    """Mean membrane state of each slot's cells. state is (n, batch)."""
    s = np.asarray(state)
    if s.ndim == 2:
        s = s[:, 0]
    return {k: float(np.mean(s[v])) if len(v) else 0.0 for k, v in idx.items()}


def load_scale(path):
    if Path(path).exists():
        z = np.load(path, allow_pickle=False)
        return {k: float(z[k]) for k in z.files}
    return None


def normalise(values, scale):
    """Map raw activity to 0..1 with one fixed scale for every scene."""
    out = {}
    for k, v in values.items():
        s = (scale or {}).get(k) or 1.0
        out[k] = float(np.clip(v / s, 0.0, 1.0))
    return out


def command(norm):
    """Fail closed: display-normalized values must never drive the game."""
    raise RuntimeError('Legacy mixed decoder is retired; use NamedRuntime with raw state')
