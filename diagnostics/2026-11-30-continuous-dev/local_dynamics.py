"""Replay the watched local subgraph with fixed full-graph background."""
import csv
import math

import numpy as np
from numba import njit

from shared import DT, FRAME_MS, FROZEN, OUT, read, write_json

SOURCE = OUT / "runs/path_capture"
FS = round(FRAME_MS / DT)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def save_table(path, data):
    with path.open("x",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


@njit(cache=True)
def solve(v0,g0,ref0,drive,events,continuous,dt):
    n,j = drive.shape
    values = np.empty((n,j,2),np.float32)
    fired = np.zeros((n,j),np.int8)
    v,g,ref = v0.copy(),g0.copy(),ref0.copy()
    a,b = math.exp(-dt/20),math.exp(-dt/5)
    for t in range(n):
        for i in range(j):
            ref[i] = max(0,ref[i]-1)
            if ref[i] == 0:
                # Continuous release is constant during the interval. Solve
                # the forced LIF and exponential g analytically.
                eq_g = 5*continuous[t,i]
                v[i] = -52+(v[i]+52)*a+(drive[t,i]+eq_g)*(1-a)+(g[i]-eq_g)*(a-b)/3
                g[i] = eq_g+(g[i]-eq_g)*b
                if v[i] > -45:
                    fired[t,i] = 1
                    v[i],g[i],ref[i] = -52,0,round(2.2/dt)
                else:
                    g[i] += events[t,i]
            values[t,i,0],values[t,i,1] = v[i],g[i]
    return values,fired


def forced(data, target, packet, cont,dt):
    mult = round(.1/dt)
    used = np.zeros((len(packet)*mult,len(target)),np.float64)
    used[mult-1::mult] = packet
    ref = data["initial_ref"][target] * mult
    return solve(data["initial_v"][target],data["initial_g"][target],ref,
                 np.repeat(data["state"][:,target,2],mult,axis=0),used,np.repeat(cont,mult,axis=0),dt)


def wave(z,freq,dt=DT):
    phase = np.exp(-2j*np.pi*freq*(np.arange(len(z))+.5)*dt/1000)
    return 2*(phase @ z)/len(z)


def trace_summaries(layout, slots, data, stimulus):
    rows=[]
    for col_i,c in enumerate(layout["columns"]):
        for kind, ix in c["nodes"].items():
            j=slots[ix]
            r = data["discrete"][:,j,0]
            ok = np.r_[data["initial_ref"][j],r[:-1]]<=1
            E,I,Re,Ri,Le,Li=(data["offered"][:,j,k]*ok for k in range(6))
            at = np.flatnonzero(Re+Ri)
            volt=data["state"][:,j,0]
            rows.append({"stimulus":stimulus,"split":c["split"],"eye":c["eye"],"hex":",".join(map(str,c["hex"])),
                "layer":kind,"graph_index":ix,"r1_spikes":int(data["r1"][:,col_i].sum()),
                "cell_spikes":int(data["discrete"][:,j,1].sum()),"vill_max_mv":float(volt.max()),
                "v_min_mv":float(volt.min()),"v_mean_last_300ms_mv":float(volt[-3000:].mean()),
                "accepted_e_mv":float(E.sum()),"accepted_i_mv":float(I.sum()),
                "accepted_r1_event_weight_mv":float((Re+Ri).sum()),"first_r1_arrival_ms":float(at[0]*DT) if len(at) else "",
                "accepted_l1_event_weight_mv":float((Le+Li).sum()),
                "first_deviation_from_initial_0p05_ms":next((k*DT for k in range(len(volt))
                    if abs(float(volt[k])-float(data["initial_v"][j]))>=.05),"")})
    return rows


def matched_replay(out,layout,slots,W,data,name):
    co = [k for k,c in enumerate(layout["columns"]) if c["split"] == ("validation" if name.startswith("validate") else "calibration")]
    selected = [layout["columns"][k] for k in co]
    target = np.array([slots[c["nodes"][j]] for c in selected for j in ("mi1","tm3")])
    source = np.array([slots[c["nodes"]["l1"]] for c in selected])
    local_w = W[np.ix_(source,target)].astype(np.float64)
    assert all(local_w[j,2*j]<0 and local_w[j,2*j+1]<0 for j in range(len(source)))
    raw = data["offered"][:,target,0]-data["offered"][:,target,1]
    old_l1 = data["arrivals"][:,source] @ local_w
    background = raw - old_l1
    zero = np.zeros_like(raw)
    lif = forced(data,target,raw,zero,.1)
    ve = float(np.max(np.abs(lif[0][:,:,0]-data["state"][:,target,0])))
    ge = float(np.max(np.abs(lif[0][:,:,1]-data["state"][:,target,1])))
    discrete = bool(np.array_equal(lif[1],data["discrete"][:,target,1]))
    if max(ve,ge)>.002 or not discrete:
        return {"stimulus":name,"status":"FAILED", "oracle_max_v":ve,"oracle_max_g":ge,"spike_equal":discrete},[]
    # Fixed bounded voltage-driven event-equivalent release rate, no fitted
    # parameters. Preserve the 1.8 ms delay and last known pre-window state.
    v = data["state"][:,source,0]
    delayed = np.vstack((np.broadcast_to(data["initial_v"][source],(18,len(source))),v[:-18]))
    rate = .05 / (1+np.exp(-(delayed.astype(np.float64)+51)/2))
    graded = rate @ local_w
    tonic = np.broadcast_to(graded.mean(axis=0),graded.shape).copy()
    shifted = np.roll(graded, len(graded)//4, axis=0)
    assert np.allclose(shifted.sum(axis=0),graded.sum(axis=0),rtol=0,atol=1e-8)
    model = {"lif_repaired":lif,"graded":forced(data,target,background,graded,.1),
             "tonic":forced(data,target,background,tonic,.1),
             "shifted":forced(data,target,background,shifted,.1)}
    finer = forced(data,target,background,graded,.05)
    delta = float(np.max(np.abs(model["graded"][0][:,:,0]-finer[0][1::2,:,0])))
    fine_spikes = bool(np.array_equal(model["graded"][1],finer[1].reshape(-1,2,len(target)).sum(1)))
    finite = all(np.isfinite(st).all() for st,_ in model.values())
    freq = 2.5 if name.startswith("validate") else 1.25
    optical = wave(np.repeat(data["optical"][:,co],FS,axis=0),freq)
    rows=[]
    for mode,(st,spikes) in model.items():
        coefs = wave(st[:,:,0],freq)
        for j,c in enumerate(selected):
            for k, cell_type in enumerate(("mi1","tm3")):
                z=2*j+k
                amp = coefs[z]
                l = optical[j]
                rows.append({"stimulus":name,"model":mode,"eye":c["eye"],"hex":",".join(map(str,c["hex"])),
                             "target":cell_type,"spikes":int(spikes[:,z].sum()),
                             "peak_sa_mv":float(np.max(st[:,z,0])-np.min(st[:,z,0])),
                             "harmonic_mv":float(abs(amp)), "optical_harmonic":float(abs(l)),
                             "phase_to_optical_deg":float(np.angle(amp*np.conj(l),deg=True)),
                             "abs_phase_projection_mv":float(abs((amp*np.conj(l)/max(abs(l),1e-8)).real)),
                             "observed_l1_events":int(data["arrivals"][:,source[j]].sum())})
    with (out/(name+"_local_raw.npz")).open("xb") as f:
        np.savez_compressed(f,target=target,source=source,edge_weights=local_w,background=background,
            release_rate_per_ms=rate,raw_lif_offered=raw,
            **{mode+"_state":st for mode,(st,_) in model.items()},
            **{mode+"_spikes":sp for mode,(_,sp) in model.items()})
    stable = delta<=.05 and fine_spikes and finite and all(int(sp.sum(axis=0).max())<=100 for _,sp in model.values())
    return {"stimulus":name,"status":"PASS" if stable else "FAILED","oracle_max_v":ve,"oracle_max_g":ge,
            "spike_equal":discrete,"dt_half_max_v":delta,"dt_half_spikes_equal":fine_spikes,
            "release_near_ceiling_fraction":float((rate>.045).mean())},rows


def historical(out):
    # Exploratory reuse of the fixed, already delivered historical A/B/C rows.
    with (FROZEN/"replay_results.csv").open(newline="",encoding="utf-8") as f:
        raw=list(csv.DictReader(f))
    pairs = read(FROZEN/"replay_summary.json")["eligible_motion_holdout_pairs"]
    result={}
    for typ in ("mi1","tm3"):
        cal=[r for r in raw if r["target_type"]==typ and r["split"]=="calibration" and r["condition"]=="A"]
        def project(row,lag,pol):
            p=np.deg2rad(float(row["uncalibrated_v_vs_optical_phase_deg"])) + 2*np.pi*2.5*lag/1000
            return float(float(row["uncalibrated_v_harmonic_mv"])*np.cos(p)*pol)
        best=max((np.mean([project(r,lag,pol) for r in cal]),-lag,pol) for lag in range(0,151,10) for pol in (-1,1))
        _,lag,pol=best
        eligible={}
        for pair in pairs[typ]:
            modes={m:float(np.mean([project(r,-lag,pol) for r in raw if r["pair"]==str(pair)
                    and r["target_type"]==typ and r["condition"]==m])) for m in "ABC"}
            eligible[str(pair)]={"modes":modes,"A_minus_C_mv":modes["A"]-modes["C"]}
        result[typ]={"status":"EXPLORATORY", "lag_ms_calibration_only":int(-lag),"polarity":pol,
                     "eligible_pairs":eligible}
    write_json(out/"historical_exploratory.json",result)


def readout_metrics(layout, slots, names):
    neurons=layout["readouts"]
    def traces(name):
        d=load(SOURCE/"captures"/(name+".npz"))
        x=d["discrete"][:,:,1].reshape(-1,FS,len(slots)).sum(1).astype(float)*10
        a= [slots[e["index"]] for e in neurons]
        return x[:,a],x
    def slot(typ,side):
        return next(i for i,e in enumerate(neurons) if e["type"]==typ and e["side"]==side)
    results={}
    for name in names:
        x, full=traces(name)
        dn=x[:,slot("DNp20","R")]-x[:,slot("DNp20","L")]
        dt=x[:,slot("DNa02","R")]-x[:,slot("DNa02","L")]
        fr=x[:,slot("DNpe017","R")]
        atk=x[:,[i for i,e in enumerate(neurons) if e["type"]=="MN9"]]
        results[name]={"dnp20_r_minus_l_hz":float(dn.mean()),"dna02_r_minus_l_hz":float(dt.mean()),
                       "fixed_raw_turn_deg":float(np.clip(.1*(dn+dt),-6,6).mean()),
                       "forward_candidate_rate_hz":float(fr.mean()),"mn9_spikes":int(atk.sum()/10),
                       "vnc_candidate_spikes":{k:int(full[:,[slots[i] for i in v]].sum()/10) for k,v in layout["vnc_targets"].items()}}
    # Small fixed-penalty decoder on two developer motion conditions. Output is
    # a held-out stimulus prediction only. The game uses the inherited turn.
    x=np.vstack([traces("dev_"+k)[0] for k in ("left","right")])
    cols=[slot(typ,side) for typ in ("DNp20","DNa02") for side in ("L","R")]
    x=x[:,cols]/100
    ridge=np.linalg.solve(x.T@x+.1*np.eye(len(cols)),x.T@np.repeat([-1.,1.],8))
    val={k:float(np.mean(traces("validate_"+k)[0][:,cols]/100@ridge)) for k in ("left","right")}
    return {"fixed_readouts":results,"ridge":{"weights":ridge.tolist(),"validation_scores":val,
           "applied_to_game":False},"learning_gate":{"forward":False,"attack":False}}


def run(out,check):
    historical(out)
    layout=read(SOURCE/"layout.json")
    edges=load(SOURCE/"layout.npz")
    slots={int(x):i for i,x in enumerate(edges["cells"])}
    names=[p.stem for p in sorted((SOURCE/"captures").glob("*.npz")) if "_partial" not in p.stem]
    activity=[]
    for name in names:
        check()
        d=load(SOURCE/"captures"/(name+".npz"))
        activity.extend(trace_summaries(layout,slots,d,name))
    save_table(out/"path_activity.csv",activity)
    cases, summary = [], []
    for name in ("dev_right","dev_left","validate_right","validate_left"):
        check()
        info,rows=matched_replay(out,layout,slots,edges["weights"],load(SOURCE/"captures"/(name+".npz")),name)
        cases.append(info)
        summary.extend(rows)
    if summary:
        save_table(out/"local_model_metrics.csv",summary)
    increments=[]
    for layer in ("mi1","tm3"):
        for group in sorted({(x["eye"],x["hex"]) for x in summary if x["stimulus"].startswith("validate")}):
            vals={m:float(np.mean([x["abs_phase_projection_mv"] for x in summary
                    if x["stimulus"].startswith("validate") and (x["eye"],x["hex"])==group and x["target"]==layer and x["model"]==m]))
                  for m in ("graded","tonic","shifted")}
            increments.append({"layer":layer,"eye":group[0],"hex":group[1],
                               "graded_minus_matched_controls_mv":vals["graded"]-max(vals["tonic"],vals["shifted"])})
    gate={layer:sum(x["layer"]==layer and x["graded_minus_matched_controls_mv"]>=.1 for x in increments)
          for layer in ("mi1","tm3")}
    write_json(out/"dynamics_pilot.json",{"status":"SUPPORTED" if all(x["status"]=="PASS" for x in cases)
                and any(x>=3 for x in gate.values()) else "INCONCLUSIVE",
                "numerics":cases,"heldout_increments":increments,"passing_columns":gate})
    write_json(out/"readout_pilot.json",readout_metrics(layout,slots,names))
