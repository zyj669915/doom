"""Optional column-sized IPC. Same R6 projection, evaluated before use."""
import functools
import hashlib
from pathlib import Path
import runpy
import sys
import time

import numpy as np

from settings import HERE, R5
import arena
from game_experiment import FrameEncoder

RAW_WORKER=arena.worker


@functools.lru_cache(maxsize=1)
def bridge():
    sys.path.insert(0,str(R5))
    import visual_bridge_r5

    visual_bridge_r5.ROOT=R5
    directions,*_=visual_bridge_r5.load_eye_directions()
    return FrameEncoder(directions)


def encode(raw):
    if raw is None:
        return None
    if raw.ndim==1:
        return raw
    return bridge()(raw).astype(np.float32)


def encoded_worker(op,values):
    original=RAW_WORKER(op,values)
    if op=="open":
        return [(lane,encode(frame)) for lane,frame in original]
    if op=="step":
        return [(lane,(encode(frame),reward,done,score))
                for lane,(frame,reward,done,score) in original]
    return original


def benchmark(output):
    from arena import Batch, cases, make_map
    from train import dump
    output.mkdir(parents=True,exist_ok=False)
    bank=cases(70130,("static",),16,"transport")
    maps={case.name:make_map(case,output/"wads") for case in bank}
    trial={}
    observations={}
    for mode,implementation in [("raw",RAW_WORKER),("encoded",encoded_worker)]:
        arena.worker=implementation
        rates=[]
        snapshots=[]
        with Batch(16) as engine:
            for rep in range(3):
                opened=engine.call("open",[(i,(case,maps[case.name],output,False)) for i,case in enumerate(bank)])
                sample=[]
                elapsed=0.
                total_bytes=0
                for frame in [opened]:
                    sample.extend(hashlib.sha256(encode(value).tobytes()).hexdigest() for value in frame.values())
                for _ in range(16):
                    t=time.perf_counter()
                    response=engine.call("step",[(i,(0.,0.,0.,0.)) for i in range(16)])
                    ready=[payload[0] for payload in response.values()]
                    normalized=[encode(frame) for frame in ready]
                    elapsed+=time.perf_counter()-t
                    total_bytes+=sum(frame.nbytes for frame in ready)
                    sample.extend(hashlib.sha256(x.tobytes()).hexdigest() for x in normalized)
                rates.append({"tics_per_sec":256/elapsed,"transport_bytes":total_bytes})
                snapshots.append(sample)
                engine.call("close",[(i,None) for i in range(16)])
        trial[mode]=rates
        observations[mode]=snapshots
    assert observations["raw"]==observations["encoded"]
    trial["exact_feature_inputs"]=True
    dump(output/"transport.json",trial)


def install():
    import vision
    arena.worker=encoded_worker
    native=vision.Vision
    class CompactVision(native):
        def __init__(self,batch,kind):
            super().__init__(batch,kind)
            self.encode=encode
    vision.Vision=CompactVision


if __name__=="__main__":
    from fast_transport import benchmark, install
    if sys.argv[1]=="bench":
        benchmark(Path(sys.argv[2]))
    elif sys.argv[1] in ("fit","evaluate") and "--capture" not in sys.argv:
        install()
        runpy.run_path(str(HERE/"train.py"),run_name="__main__")
    else:
        raise SystemExit("use bench OUTPUT, or fit/evaluate without GIF capture")
