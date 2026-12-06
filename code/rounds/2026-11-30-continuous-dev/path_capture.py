"""Watch selected full-graph edges and source/target states at 0.1 ms."""
import csv
import hashlib
import json

import numpy as np
from numba import njit
import pyarrow.feather as feather

from shared import BRAIN_MANIFEST, DATA, DT, FRAME_MS, GRAPH, OUT, arm, read, write_json

module_d = arm("D", "brain")
module_a = arm("A", "brain")
advance = module_d.advance
FS = round(FRAME_MS / DT)
RESP_COLS = ("total_E", "total_I", "R1_E", "R1_I", "L1_E", "L1_I")


@njit(cache=True)
def record(ptr, post, w, v, g, ref, drive, q, qc, cursor, steps, dt, counts, active, flags, nactive,
           cells, slot_for, src_role, offset, state, disc, offered, arrivals):
    duration = round(2.2 / dt)
    for k in range(offset, offset + steps):
        slot = cursor % len(q)
        for e0 in range(qc[slot]):
            src = q[slot, e0]
            source_slot = slot_for[src]
            if source_slot >= 0:
                arrivals[k, source_slot] += 1
            for e in range(ptr[src], ptr[src + 1]):
                dest_slot = slot_for[post[e]]
                if dest_slot < 0:
                    continue
                weight = w[e]
                polarity = int(weight < 0)
                offered[k, dest_slot, polarity] += abs(weight)
                if src_role[src] > 0:
                    offered[k, dest_slot, 2 * src_role[src] + polarity] += abs(weight)
        cursor = advance(ptr, post, w, v, g, ref, drive, q, qc, cursor, 1, dt, counts, active, flags, nactive)
        for j, c in enumerate(cells):
            state[k, j, 0] = v[c]
            state[k, j, 1] = g[c]
            state[k, j, 2] = drive[c]
            disc[k, j, 0] = ref[c]
            disc[k, j, 1] = ref[c] == duration
            disc[k, j, 2] = flags[c]
    return cursor


def band(value):
    return np.full((480, 640, 3), value, np.uint8)


def grating(sign, origin, period, speed, low, high):
    x = np.arange(640)
    return [np.broadcast_to(np.where((x-origin-sign*speed*k)%period < period/2, high,low).astype("u1")[None,:,None],
                            (480,640,3)).copy() for k in range(8)]


def spots():
    for name, left in (("spot_left", True), ("spot_right", False)):
        z = band(0)
        z[80:400, 70:220 if left else 70] = 225
        if not left:
            z[80:400, 420:570] = 225
        yield name, [z] * 8


def select(brain):
    cols = [s | {"split": b["split"]} for b in read(OUT / "column_mapping.json")["blocks"] for s in b["columns"]
            if b["split"] != "heldout" or s["hex"] in ([27,31],[27,32])]
    ann = feather.read_table(DATA / "annotations.feather",
                            columns=["bodyId","type","somaSide","assignedOlHex1","assignedOlHex2"],
                            memory_map=True).to_pandas().set_index("bodyId").loc[brain.ids]
    typ = ann.type.fillna("").to_numpy(dtype=str)
    side = ann.somaSide.fillna("").to_numpy(dtype=str)
    xy = ann[["assignedOlHex1","assignedOlHex2"]].to_numpy()
    ptr, post, weight = brain.ptr, brain.post, brain.weight

    def strongest(node, tests, eye):
        result = {}
        for e in range(ptr[node], ptr[node + 1]):
            j = int(post[e])
            if side[j] != eye or not tests(typ[j]):
                continue
            strength = abs(float(weight[e]))
            if j not in result or strength > result[j]:
                result[j] = strength
        return sorted(result, key=lambda j: (-result[j], j))

    # First find the strongest observed inputs of named classes for selected T4 targets.
    t4cells = {c["t4_shared_example"] for c in cols}
    indices = np.flatnonzero(np.isin(post, list(t4cells)))
    incoming_source = np.searchsorted(ptr, indices, side="right") - 1
    t4inputs = {}
    for t4 in t4cells:
        keep = {}
        for e, j in zip(indices, incoming_source):
            if post[e] != t4 or typ[j] not in ("Mi4","Mi9","CT1"):
                continue
            key = str(typ[j])
            rank = abs(float(weight[e]))
            if key not in keep or rank > keep[key][0]:
                keep[key] = (rank, int(j))
        t4inputs[t4] = {k: j for k, (_, j) in keep.items()}

    for c in cols:
        coord = (xy == c["hex"]).all(axis=1) & (side == c["eye"])
        roles = {kind.lower(): int(j[0]) for kind in ("L2","L3")
                 if len(j := np.flatnonzero(coord & (typ == kind))) == 1}
        if "l2" in roles:
            l2 = roles["l2"]
            for kind in ("Tm1","Tm2"):
                members = strongest(l2, lambda k: k == kind, c["eye"])
                if members:
                    roles[kind.lower()] = members[0]
            pool = [j for k in ("tm1","tm2") if k in roles for j in
                    strongest(roles[k], lambda x: x in ("T5a","T5b","T5c","T5d"), c["eye"])]
            if pool:
                roles["t5"] = sorted(set(pool), key=lambda j: (-pool.count(j), pool.index(j), j))[0]
        c["nodes"] = {"l1": c["l1"], "mi1": c["mi1"], "tm3": c["tm3"], "t4": c["t4_shared_example"], **roles,
                      **{k.lower(): v for k, v in t4inputs[c["t4_shared_example"]].items()}}
    readouts = read(BRAIN_MANIFEST)["readouts"]
    dn = next(r["index"] for r in readouts if r["type"] == "DNpe017" and r["side"] == "R")
    vnc = {}
    for kind in ("vnc_intrinsic","vnc_motor"):
        es = [e for e in range(ptr[dn],ptr[dn+1]) if brain.superclass[post[e]] == kind]
        vnc[kind] = [int(post[e]) for e in sorted(es,key=lambda e:(-abs(float(weight[e])),int(post[e])))[:4]]
    cells = np.array(sorted({i for c in cols for i in c["nodes"].values()}
                            | {r["index"] for r in readouts} | {i for x in vnc.values() for i in x}), dtype=np.int32)
    slot = np.full(brain.n, -1, np.int32)
    slot[cells] = np.arange(len(cells),dtype=np.int32)
    family = np.zeros(brain.n, np.uint8)
    family[typ == "R1-R6"] = 1
    family[typ == "L1"] = 2
    w = np.zeros((len(cells),len(cells)),np.float32)
    all_edges = []
    for j in cells:
        for e in range(ptr[j],ptr[j+1]):
            if slot[post[e]] >= 0:
                a, b = slot[j], slot[post[e]]
                w[a,b] += weight[e]
                all_edges.append([int(j),int(post[e]),float(weight[e]),int(round(abs(float(weight[e]))/.275))])
    return cols, readouts, vnc, cells, slot, family, w, all_edges, [
        {"index":int(i),"body_id":int(brain.ids[i]),"type":str(typ[i]),"side":str(side[i])} for i in cells]


def snapshot(brain):
    fields = ("v","g","drive","refractory","queue","queue_count","counts","luminance",
              "active","active_flag","nactive","stim","cursor","total_spikes","sim_ms")
    return {key: (z.copy() if isinstance((z:=getattr(brain,key)),np.ndarray) else z) for key in fields}


def capture(module, brain, retina, frames, gain, cells, slots, family, cols, path, check):
    n, steps = len(cells), len(frames)*FS
    state = np.zeros((steps,n,3),np.float32)
    discrete = np.zeros((steps,n,3),np.int16)
    offered = np.zeros((steps,n,6),np.float64)
    arrive = np.zeros((steps,n),np.uint8)
    initial_v, initial_g, initial_ref = (a[cells].copy() for a in (brain.v,brain.g,brain.refractory))
    optical, r1, totals = [], [], []
    offset = 0

    def instrument(*args):
        return record(*args,cells,slots,family,offset,state,discrete,offered,arrive)

    def save(dest):
        with dest.open("xb") as f:
            np.savez_compressed(f,state=state[:offset], discrete=discrete[:offset], offered=offered[:offset],
                               arrivals=arrive[:offset], initial_v=initial_v,initial_g=initial_g,initial_ref=initial_ref,
                               optical=np.asarray(optical), r1=np.asarray(r1), total_spikes=np.asarray(totals))
    original = module.advance
    module.advance = instrument
    try:
        for frame in frames:
            check()
            resp = retina.step(frame)
            cnt, _ = brain.step(resp,FRAME_MS,retina_gain_vec=gain*retina.rgain)
            optical.append([float(np.average(resp[[r["slot"] for r in c["retina"]]],
                            weights=[r["contact_count"] for r in c["retina"]])) for c in cols])
            r1.append([int(cnt[[r["index"] for r in c["retina"]]].sum()) for c in cols])
            totals.append(int(cnt.sum()))
            offset += FS
    except BaseException:
        if offset:
            save(path.with_name(path.stem+"_partial.npz"))
        raise
    finally:
        module.advance = original
    save(path)
    return {"total_spikes":sum(totals), "frames":len(frames), "stage_targets":n}


def run(out, check):
    if not (OUT / "runs/audit_pair/pair6_audit.json").is_file():
        raise RuntimeError("T01 provenance audit required")
    data = out / "captures"
    data.mkdir()
    brain = module_d.StimBrain(GRAPH)
    cols, readouts, vnc, cells, slots, family, weights, edges, info = select(brain)
    write_json(out/"layout.json",{"columns":cols,"cells":info,"readouts":readouts,"vnc_targets":vnc,
                                "all_local_edges":edges, "offered_columns":list(RESP_COLS)})
    np.savez(out/"layout.npz", cells=cells,weights=weights)
    cls = arm("D","retina").Retina
    retina = cls(brain.uv, mode="lattice")
    for _ in range(3):
        check()
        brain.step(retina.step(band(0)), FRAME_MS,retina_gain_vec=20*retina.rgain)
    warm, adapt = snapshot(brain), retina.adapt.copy()
    pattern = {f"{nm}_{pos}":grating(s,pos,64,16,25,230) for nm,s in (("right",1),("left",-1)) for pos in (0,8)}
    patterns = pattern | {f"{tier}_{side}":grating(s,3,period,delta,low,hi)
                          for tier,period,delta,low,hi in (("dev",128,16,50,205),("validate",80,20,40,180))
                          for side,s in (("right",1),("left",-1))}
    patterns |= {"on":[band(45)]*4+[band(205)]*4, "off":[band(205)]*4+[band(45)]*4,
                 "black":[band(0)]*8}
    patterns.update(dict(spots()))
    summaries = {}
    for name, frames in patterns.items():
        for key, item in warm.items():
            setattr(brain,key,item.copy() if isinstance(item,np.ndarray) else item)
        retina.adapt[:] = adapt
        retina.last_node.fill(0)
        summaries[name] = capture(module_d,brain,retina,frames,20,cells,slots,family,cols,data/f"{name}.npz",check)
        print("D",name,summaries[name],flush=True)
    # Original entry arm, identical initial light history for one independent check.
    del brain, retina, warm
    brain = module_a.StimBrain(GRAPH)
    retina = arm("A","retina").Retina(brain.uv, mode="lattice")
    for _ in range(3):
        check()
        brain.step(retina.step(band(0)),FRAME_MS,retina_gain_vec=retina.rgain)
    summaries["A_right_0"] = capture(module_a,brain,retina,pattern["right_0"],1,cells,slots,family,cols,
                                     data/"A_right_0.npz",check)
    write_json(out/"capture_summary.json",summaries)
