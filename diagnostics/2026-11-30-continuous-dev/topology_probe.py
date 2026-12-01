"""Check if the tiny pilot has legal exact-strength topology swaps."""
import itertools

import numpy as np

from local_dynamics import forced, load
from shared import OUT, read, write_json


def run(out,check):
    base=OUT/"runs/local_dynamics"
    cap=OUT/"runs/path_capture"
    columns=[c for c in read(cap/"layout.json")["columns"] if c["split"]=="validation"]
    groups=[(c["eye"],typ) for c in columns for typ in ("mi1","tm3")]
    eyes=[c["eye"] for c in columns]
    first=load(base/"validate_right_local_raw.npz")
    w=first["edge_weights"].copy()
    edges=list(zip(*np.nonzero(w)))
    candidates=[]
    for (a,b),(c,d) in itertools.combinations(edges,2):
        if a==c or b==d or eyes[a]!=eyes[c] or groups[b]!=groups[d]:
            continue
        if w[a,b]!=w[c,d] or w[a,d]!=0 or w[c,b]!=0:
            continue
        if w[a,b]!=0:
            candidates.append([int(a),int(b),int(c),int(d)])
    controls={}
    if candidates:
        a,b,c,d=candidates[0]
        tmp=w.copy()
        tmp[a,b]=tmp[c,d]=0
        tmp[a,d],tmp[c,b]=w[a,b],w[c,d]
        for axis in (0,1):
            assert np.array_equal((w!=0).sum(axis=axis),(tmp!=0).sum(axis=axis))
            assert np.array_equal(w.sum(axis=axis),tmp.sum(axis=axis))
        for name in ("validate_right","validate_left"):
            check()
            picked=load(base/(name+"_local_raw.npz"))
            data=load(cap/"captures"/(name+".npz"))
            background=picked["background"]
            vals,_=forced(data,picked["target"],background,picked["release_rate_per_ms"]@tmp,.1)
            controls[name]={"max_voltage_delta_mv":float(
                np.abs(vals[:,:,0]-picked["graded_state"][:,:,0]).max())}
    write_json(out/"topology_feasibility.json",{"method":"isolated same-eye, same-target-type, exact-signed-contact swap; no self/duplicate",
        "n_sources":w.shape[0],"n_targets":w.shape[1],"n_edges":len(edges),
        "legal_swaps":candidates,"tested_effects":controls,
        "status":"EXPLORATORY" if candidates else "BLOCKED_ON_LOCAL_INVARIANTS"})

