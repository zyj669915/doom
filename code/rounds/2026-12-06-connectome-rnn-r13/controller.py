"""Visual-only MaleCNS controller, inspired by FLYNN (not a physiological simulation).

The original graph remains read-only. Only confirmed connectome edges are used.
Direct L1/L2/L3 input intentionally bypasses incomplete photoreceptor anatomy.
The only fitted parameters in this first pilot are the DN action-readout weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


DEFAULT_ROOT = Path(r"D:\fly\connectome_raw\remote_r5\diagnostics\2026-12-01-full-vision-r5")
DT = 0.2  # virtual scene seconds per control step, not neural physiology


def read_graph(root):
    root = Path(root)
    manifest = json.loads((root / "compiled/manifest.json").read_text(encoding="utf-8"))
    arrays = {}
    for entry in manifest["arrays"]:
        path = root / "compiled" / entry["file"]
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Invalid compiled file size: {path}")
        arrays[entry["name"]] = np.memmap(path, dtype=entry["dtype"], mode="r", shape=tuple(entry["shape"]))
    return arrays, manifest


def eye_directions(root, n):
    z = np.load(Path(root) / "eye_directions.npz", allow_pickle=False)
    directions = np.empty((n, 3), dtype=np.float32)
    filled = np.zeros(n, bool)
    for side in ("left", "right"):
        idx = z[f"{side}_column"]
        if np.any(filled[idx]) or len(np.unique(idx)) != len(idx):
            raise ValueError("Duplicate eye-column IDs")
        directions[idx] = z[f"{side}_direction"]
        filled[idx] = True
    if not filled.all() or not np.allclose(np.linalg.norm(directions, axis=1), 1, atol=1e-5):
        raise ValueError("Incomplete eye directions")
    return directions


def sample_panorama(frame, directions):
    """Equirectangular RGB/grayscale frame; x=0 is behind, x=W/2 is forward.

    Horizontal coordinates wrap, not clamp. All measured eye directions receive
    their own line of sight; no artificial edge replication outside a 90° view.
    """
    frame = np.asarray(frame, dtype=np.float32)
    if frame.ndim == 3:
        frame = frame.mean(axis=2)
    if frame.ndim != 2:
        raise ValueError("Expected an HxW or HxWxC panorama normalized to [0,1]")
    if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
        raise ValueError("Panorama must be normalized to [0,1]")
    h, w = frame.shape
    az = np.arctan2(directions[:, 1], directions[:, 0])
    el = np.arcsin(np.clip(directions[:, 2], -1, 1))
    x = ((0.5 - az / (2 * np.pi)) * w - 0.5) % w
    y = np.clip((0.5 - el / np.pi) * h - 0.5, 0, h - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = (x0 + 1) % w, np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return ((1-fx)*(1-fy)*frame[y0,x0] + fx*(1-fy)*frame[y0,x1]
            + (1-fx)*fy*frame[y1,x0] + fx*fy*frame[y1,x1]).astype(np.float32)


def sample_perspective(frame, directions, hfov_deg=90, neutral=0.5):
    """Fallback for legacy single-camera frames: unobserved rays stay neutral.

    This prevents fake visual input, but is NOT a replacement for a panorama.
    """
    frame = np.asarray(frame, dtype=np.float32)
    if frame.ndim == 3:
        frame = frame.mean(axis=2)
    h, w = frame.shape
    focal = (w / 2) / np.tan(np.deg2rad(hfov_deg / 2))
    forward, left, up = directions.T
    safe = np.maximum(forward, 1e-9)
    x = (w-1)/2 - focal*left/safe
    y = (h-1)/2 - focal*up/safe
    visible = (forward > 0) & (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    out = np.full(len(directions), neutral, dtype=np.float32)
    u, v = x[visible], y[visible]
    i, j = u.astype(int), v.astype(int)
    a, b = u-i, v-j
    i1, j1 = np.minimum(i+1,w-1), np.minimum(j+1,h-1)
    out[visible] = ((1-a)*(1-b)*frame[j,i]+a*(1-b)*frame[j,i1]+(1-a)*b*frame[j1,i]+a*b*frame[j1,i1])
    return out, visible


def infer_l3_columns(a, typ, threshold=.8, kind="L3"):
    """Infer missing lamina column IDs from real same-side synaptic neighbors.

    Validate the identical voting rule on all already-mapped L3 neurons first.
    Never edit the released column array or add a connection. This cross-eye
    transfer is a hypothesis, not a measurement of the missing columns.
    """
    col = np.array(a["neuron_column"],copy=True)
    side = a["neuron_side"]
    ptr, post, count = a["csr_indptr"], a["csr_indices"], a["csr_count"]
    anchor = np.isin(typ,["R1-R6","L1","L2","L5","Mi1","Mi4","Mi9","Tm9","Tm1","Tm2","Tm3","Tm4","Tm20"]) & (col>=0) & (typ!=kind)
    l3 = typ==kind
    votes = {}
    for i in np.flatnonzero(anchor):
        start,end = ptr[i:i+2]
        targets = post[start:end]
        for j,c in zip(targets[l3[targets] & (side[targets]==side[i])],count[start:end][l3[targets] & (side[targets]==side[i])]):
            votes.setdefault(int(j),Counter())[int(col[i])] += int(c)
    for i in np.flatnonzero(l3):
        start,end = ptr[i:i+2]
        targets = post[start:end]
        keep = anchor[targets] & (side[targets]==side[i])
        for j,c in zip(targets[keep],count[start:end][keep]):
            votes.setdefault(int(i),Counter())[int(col[j])] += int(c)
    known_total=known_correct=0
    proposals=[]
    for i,v in votes.items():
        best,n=v.most_common(1)[0]
        conf=n/sum(v.values())
        if conf < threshold:
            continue
        if col[i]>=0:
            known_total+=1
            known_correct+=int(col[i]==best)
        else:
            proposals.append((i,best,conf,sum(v.values())))
    if not known_total or known_correct/known_total < .98:
        raise RuntimeError(f"{kind} inference fails reference-column validation")
    for i,best,_,_ in proposals:
        col[i]=best
    audit=dict(rule="same-side weighted synapse vote, both directions",threshold=threshold,kind=kind,
               known_accepted=known_total,known_correct=known_correct,
               inferred=len(proposals),remaining=int((l3&(col<0)).sum()),
               inferred_rows=[dict(body_id=int(a["neuron_body_id"][i]),column=int(best),
                                   vote_fraction=float(conf),contact_votes=int(n)) for i,best,conf,n in proposals])
    return col,audit


def infer_lamina_columns(a, typ):
    """Combine independently validated proposals without feeding inferred labels back."""
    merged=np.array(a["neuron_column"],copy=True)
    audits={}
    for kind in ("L1","L2","L3"):
        proposal,audit=infer_l3_columns(a,typ,kind=kind)
        keep=(typ==kind)&(merged<0)&(proposal>=0)
        merged[keep]=proposal[keep]
        audits[kind]=audit
    return merged,dict(inferred=sum(v['inferred'] for v in audits.values()),
                       inferred_l3=audits['L3']['inferred'],by_type=audits)


class Connectome:
    def __init__(self, root, min_contacts=5, gain=2.5, alpha=0.75, infer_l3=False, readout="dn", infer_all_lamina=False):
        a, m = read_graph(root)
        self.n = len(a["neuron_body_id"])
        self.body_ids = np.asarray(a["neuron_body_id"])
        typ = np.asarray(m["strings"]["type"])[a["neuron_type"]]
        sc = np.asarray(m["strings"]["superclass"])[a["neuron_superclass"]]
        original_col = np.asarray(a["neuron_column"])
        if infer_all_lamina:
            col,self.column_audit=infer_lamina_columns(a,typ)
        else:
            col,self.column_audit = infer_l3_columns(a,typ) if infer_l3 else (original_col,{"inferred":0})
        self.directions = eye_directions(root, len(a["column_side"]))
        self.inputs = np.flatnonzero(np.isin(typ, ["L1", "L2", "L3"]) & (col >= 0))
        self.input_col = col[self.inputs]
        self.dn = np.flatnonzero(sc == "descending_neuron")
        self.motors = np.flatnonzero(sc == "vnc_motor")
        self.outputs = self.dn if readout=="dn" else self.motors
        self.alpha = np.float32(alpha)
        self.gain = float(gain)
        # Source CSR is pre -> post. transpose so W @ h propagates pre -> post.
        ptr, post, counts = a["csr_indptr"], a["csr_indices"], a["csr_count"]
        keep = counts >= min_contacts
        pre = np.repeat(np.arange(self.n, dtype=np.int32), np.diff(ptr))[keep]
        target = post[keep]
        sign = np.asarray(a["neuron_sign"])
        weight = np.log1p(counts[keep].astype(np.float32)) * sign[pre].astype(np.float32)
        valid = weight != 0
        w = csr_matrix((weight[valid], (target[valid], pre[valid])), shape=(self.n,self.n), dtype=np.float32)
        # Normalize incoming absolute strength, not topology. This is engineering,
        # not a measured conductance. Uncertain signs remain silent, not invented.
        scale = np.asarray(abs(w).sum(axis=1)).ravel()
        w.data *= np.repeat(np.float32(gain)/np.maximum(scale, 1), np.diff(w.indptr))
        self.W = w
        self.stats = dict(neurons=self.n, source_edges=len(post), threshold_edges=int(keep.sum()),
                          nonzero_edges=int(w.nnz), min_contacts=min_contacts,
                          input_cells=len(self.inputs), output_dn_cells=len(self.dn),
                          vnc_motor_cells=len(self.motors), input_columns=len(np.unique(self.input_col)),
                          readout=readout, readout_cells=len(self.outputs),
                          input_counts={t:int((typ[self.inputs]==t).sum()) for t in ("L1","L2","L3")},
                          unmapped_l_cells={t:int(((typ==t)&(col<0)).sum()) for t in ("L1","L2","L3")},
                          original_unmapped_l_cells={t:int(((typ==t)&(original_col<0)).sum()) for t in ("L1","L2","L3")},
                          inferred_l3=self.column_audit.get("inferred_l3",self.column_audit["inferred"]),
                          inferred_lamina=self.column_audit["inferred"],
                          graph_manifest_sha256=hashlib.sha256((Path(root)/"compiled/manifest.json").read_bytes()).hexdigest())

    def state(self, batch=1):
        return np.zeros((self.n,batch), dtype=np.float32)

    def step(self, columns, state, steps=5, connected=True, silent_dn=False):
        columns = np.asarray(columns, dtype=np.float32)
        if columns.ndim == 1:
            columns = columns[None,:]
        if columns.shape != (state.shape[1],len(self.directions)):
            raise ValueError("One intensity per eye column and batch member required")
        # Direct contrast input to genuine lamina cells; no target/pose input.
        drive = (columns[:,self.input_col].T - np.float32(0.5)) * np.float32(4)
        for _ in range(steps):
            if silent_dn:
                state[self.dn] = 0
            z = self.W @ state if connected else np.zeros_like(state)
            z[self.inputs] += drive
            state = (1-self.alpha)*state + self.alpha*np.tanh(z)
            if silent_dn:
                state[self.dn] = 0
        return state


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


class BeaconArena:
    """Simple non-combat visual plant. Controller sees only rendered pixels."""
    def __init__(self, rng, bearing, distance):
        self.rng = rng
        self.x = self.y = self.yaw = 0.
        self.goal = distance*np.array([np.cos(bearing),np.sin(bearing)])
        self.phase = rng.uniform(-np.pi,np.pi)
        self.brightness = rng.uniform(.80,.98)
        self.az = ((.5-(np.arange(360)+.5)/360)*2*np.pi)[None,:]
        self.el = ((.5-(np.arange(90)+.5)/90)*np.pi)[:,None]

    def measure(self):
        dx,dy = self.goal-np.array([self.x,self.y])
        return float(wrap(np.arctan2(dy,dx)-self.yaw)), float(np.hypot(dx,dy))

    def render(self, black=False):
        angle,distance = self.measure()
        if black:
            return np.full((90,360),.5,np.float32)
        delta = wrap(self.az-angle)
        width = np.arctan2(.22,max(distance,.1))
        blob = np.exp(-.5*((delta/width)**2+(self.el/(1.25*width))**2))
        background = .5 + .018*np.sin(7*(self.az+self.yaw)+self.phase)*np.cos(4*self.el)
        return np.clip(background+(self.brightness-.5)*blob,0,1).astype(np.float32)

    def teacher(self):
        angle,distance = self.measure()
        return np.array([np.clip(angle/0.8,-1,1), np.clip((distance-.35)/1.2,0,1)*max(0,np.cos(angle))],np.float32)

    def act(self, action):
        self.yaw = float(wrap(self.yaw+DT*1.6*np.clip(action[0],-1,1)))
        speed = DT*.9*np.clip(action[1],0,1)
        self.x += speed*np.cos(self.yaw)
        self.y += speed*np.sin(self.yaw)


def fit_ridge(x, y, reg=.03):
    # No intercept: absent neural activity cannot produce a learned action.
    x,y = np.asarray(x,dtype=np.float64), np.asarray(y,dtype=np.float64)
    scale = max(float(np.mean(np.sum(x*x,axis=1))),1e-12)
    return (x.T @ np.linalg.solve(x@x.T + np.eye(len(x))*reg*scale,y)).astype(np.float32)


def collect(net, seed, count, steps, batch=12, history=2):
    rng = np.random.default_rng(seed)
    features, targets, direct = [],[],[]
    for start in range(0,count,batch):
        scenes = [BeaconArena(rng,rng.uniform(-1.55,1.55),rng.uniform(.35,4.2)) for _ in range(min(batch,count-start))]
        state = net.state(len(scenes))
        columns = np.stack([sample_panorama(scene.render(),net.directions) for scene in scenes])
        # Learn on multiple time points, including the startup state and recurrent
        # history. The teacher only supplies actions during data collection.
        for j in range(history):
            if j:
                for scene in scenes:
                    scene.act(scene.teacher())
                columns = np.stack([sample_panorama(scene.render(),net.directions) for scene in scenes])
            state = net.step(columns,state,steps)
            features.append(state[net.outputs].T.copy())
            direct.append(columns-.5)
            targets.append(np.stack([scene.teacher() for scene in scenes]))
    return np.concatenate(features),np.concatenate(targets),np.concatenate(direct)


def evaluate(net, readout, seed, steps, episodes, horizon, condition):
    rng = np.random.default_rng(seed)
    scenes = [BeaconArena(rng,(-1 if i%2 else 1)*rng.uniform(.5,1.25),rng.uniform(1.6,2.8)) for i in range(episodes)]
    state = net.state(episodes)
    initial = [scene.measure() for scene in scenes]
    trajectories = [[] for _ in scenes]
    # Batched closed loop, no reset between frames and no teacher at execution.
    for j in range(horizon):
        cols = np.stack([sample_panorama(s.render(black=condition=="no_vision"),net.directions) for s in scenes])
        state = net.step(cols,state,steps,connected=condition!="no_edges",silent_dn=condition=="no_dn")
        out = state[net.outputs].T@readout
        for i,scene in enumerate(scenes):
            action = np.clip(out[i],[-1,0],[1,1])
            scene.act(action)
            angle,distance = scene.measure()
            trajectories[i].append(dict(t=j+1,bearing_rad=angle,distance=distance,turn=float(action[0]),forward=float(action[1])))
    rows=[]
    for ini,scene,track in zip(initial,scenes,trajectories,strict=True):
        end = scene.measure()
        closest = min(r["distance"] for r in track)
        rows.append(dict(initial_bearing_rad=ini[0],initial_distance=ini[1],final_bearing_rad=end[0],
                         final_distance=end[1],closest_distance=closest,
                         reached=bool(closest<.65), settled=bool(all(r["distance"]<.65 for r in track[-5:])),
                         turns=sum(abs(r["turn"])>.05 for r in track),
                         moves=sum(r["forward"]>.05 for r in track),trajectory=track))
    return dict(condition=condition,reached=sum(r["reached"] for r in rows),settled=sum(r["settled"] for r in rows),episodes=episodes,
                mean_final_distance=float(np.mean([r["final_distance"] for r in rows])),trials=rows)


def run(args):
    net = Connectome(args.root,args.min_contacts,args.gain,infer_l3=args.infer_l3,readout=args.readout,infer_all_lamina=args.infer_all_lamina)
    print(json.dumps(net.stats),flush=True)
    x,y,_ = collect(net,1729,args.train,args.steps,history=args.history)
    model = fit_ridge(x,y)
    xv,yv,_ = collect(net,8191,args.validation,args.steps,history=args.history)
    pred = xv@model
    print("held-out MAE",np.mean(abs(pred-yv),axis=0),flush=True)
    report = dict(model="fixed topology, fixed signed normalized weights, leaky rate RNN, trained linear readout",
                  settings=vars(args)|{"root":str(args.root),"output":str(args.output)},graph=net.stats,
                  held_out_mae=np.mean(abs(pred-yv),axis=0).tolist(),
                  held_out_turn_sign=float(np.mean(np.sign(pred[:,0])==np.sign(yv[:,0]))),conditions={})
    conditions=("connected","no_vision","no_edges") + (("no_dn",) if args.readout=="vnc" else ())
    for condition in conditions:
        result = evaluate(net,model,args.eval_seed,args.steps,args.episodes,args.horizon,condition)
        report["conditions"][condition]=result
        print(condition,result["reached"],"/",result["episodes"],"settled",result["settled"],"mean final distance",result["mean_final_distance"],flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/"readout.npz",weights=model,body_ids=net.body_ids[net.outputs])
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    (args.output/"column_audit.json").write_text(json.dumps(net.column_audit,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--min-contacts",type=int,default=5)
    p.add_argument("--gain",type=float,default=2.5)
    p.add_argument("--steps",type=int,default=5)
    p.add_argument("--train",type=int,default=120)
    p.add_argument("--validation",type=int,default=24)
    p.add_argument("--episodes",type=int,default=6)
    p.add_argument("--horizon",type=int,default=32)
    p.add_argument("--history",type=int,default=2)
    p.add_argument("--infer-l3",action="store_true")
    p.add_argument("--infer-all-lamina",action="store_true")
    p.add_argument("--readout",choices=("dn","vnc"),default="dn")
    p.add_argument("--eval-seed",type=int,default=43821)
    run(p.parse_args())
