"""Episode, split, checkpoint, and training admission infrastructure."""
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from shared import sha, write_json

SPLITS = {"development": (40991,40997), "validation": (41027,41037), "test": (41101,41113,41123,41141)}
assert len(set(sum(SPLITS.values(),()))) == sum(map(len,SPLITS.values()))


@dataclass(frozen=True)
class Step:
    pixels: np.ndarray | None
    reward: float
    terminated: bool
    truncated: bool
    info: dict


def reward_turn(before, after, turn, settled):
    return (abs(before)-abs(after))/30 - .002*abs(turn) + float(settled)


def training_admission(evidence):
    for channel in ("forward","attack"):
        channel_evidence = evidence.get(channel,{})
        if not (channel_evidence.get("verified_neural_channel") is True
                and channel_evidence.get("independent") is True
                and channel_evidence.get("matched_controls_passed") is True
                and channel_evidence.get("evidence_sha256")):
            raise PermissionError(f"Internal plasticity admission blocked by {channel}")


def checkpoint(folder, frozen_assets, initial_parameters, current_parameters, state):
    """Write an independent portable parameter delta and manifest."""
    directory=Path(folder)
    directory.mkdir(exist_ok=False)
    if initial_parameters.shape != current_parameters.shape:
        raise ValueError("parameter shape changed")
    delta=np.asarray(current_parameters,dtype=np.float64)-np.asarray(initial_parameters,dtype=np.float64)
    with (directory/"parameters.npz").open("xb") as f:
        np.savez_compressed(f,initial=initial_parameters,current=current_parameters,delta=delta)
    write_json(directory/"checkpoint.json",{"state":state,"frozen_sha256":
        {str(p):sha(p) for p in frozen_assets},"parameters_sha256":sha(directory/"parameters.npz"),
        "n_changed":int(np.count_nonzero(delta)), "delta_l2":float(np.linalg.norm(delta))})


def toy_rule():
    """One presynaptic trace, a paired causal update and two controls."""
    tau_ms=20
    eligibility=0.0
    # Fully local micrograph fixture, no game or production parameter use.
    for tick in range(31):
        eligibility*=math.exp(-1/tau_ms)
        if tick==10:
            eligibility+=1
    case={"paired_reward":.01*eligibility, "zero_reward":0.0,
          "reward_before_event":0.0, "negative_reward":-.01*eligibility}
    assert abs(case["paired_reward"]-.01*math.exp(-1))<1e-12
    assert case["negative_reward"] == -case["paired_reward"]
    return case
