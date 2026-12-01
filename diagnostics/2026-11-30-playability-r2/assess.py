"""Read-only scientific summaries from raw captures, with cross-run parity."""
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from shared import OUT,FROZEN,DT,read,write_json

P=OUT/"runs/path_capture"
Q=OUT/"runs/local_dynamics"
FLAGS=("right_0","right_8","left_0","left_8")


def load(p):
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def main():
    layout=read(P/"layout.json")
    archived=read(FROZEN/"replay_raw/columns.json")
    slots={int(k):i for i,k in enumerate(load(P/"layout.npz")["cells"])}
    common=[(i,slots[c["target_index"]]) for i,c in enumerate(archived["targets"]) if c["target_index"] in slots]
    assert len(common)==24
    oracle=[]
    for stim in FLAGS:
        a=load(FROZEN/f"replay_raw/{stim}_capture.npz")
        b=load(P/f"captures/{stim}.npz")
        x,y=map(list,zip(*common))
        assert np.array_equal(a["state"][:,x,:],b["state"][:,y,:])
        assert np.array_equal(a["discrete"][:,x,:],b["discrete"][:,y,:])
        oracle.append({"stimulus":stim,"cells":len(common),"exact_v_g_drive_ref_spike_active":True})
    write_json(OUT/"capture_parity.json",oracle)

    pathways=[]
    for stim in (*FLAGS,"on","off","dev_left","dev_right","validate_left","validate_right"):
        d=load(P/f"captures/{stim}.npz")
        for c in layout["columns"]:
            for kind in ("t4","t5"):
                if kind not in c["nodes"]:
                    continue
                j=slots[c["nodes"][kind]]
                v=d["state"][:,j,0]
                pathways.append({"stimulus":stim,"eye":c["eye"],"hex":",".join(map(str,c["hex"])),
                    "split":c["split"],"cell_index":c["nodes"][kind],"class":kind, "spikes":int(d["discrete"][:,j,1].sum()),
                    "step_100ms_delta_mv": float(v[4000:5000].mean()-v[3000:4000].mean()) if stim in ("on","off") else "",
                    "peak_to_peak_mv":float(v.max()-v.min()),"max_v_mv":float(v.max())})
    with (OUT/"t4_t5_responses.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(pathways[0]))
        w.writeheader()
        w.writerows(pathways)
    by_type={}
    for kind in ("t4","t5"):
        nodes={c["nodes"][kind] for c in layout["columns"] if kind in c["nodes"]}
        before_label={k:sum(k in c["nodes"] for c in layout["columns"] if kind in c["nodes"])
                      for k in (("mi1","tm3","mi4","mi9","ct1") if kind=="t4" else ("l2","tm1","tm2"))}
        subset=[r for r in pathways if r["class"]==kind]
        by_type[kind]={"unique_n":len(nodes),"candidate_source_type_coverage":before_label,
                     "total_spikes_across_selected_records":sum(r["spikes"] for r in subset),
                     "median_step_delta_mv":{s:float(np.median([r["step_100ms_delta_mv"] for r in subset if r["stimulus"]==s]))
                                             for s in ("on","off")},
                     "motion_peak_to_peak_max_mv":max(r["peak_to_peak_mv"] for r in subset if r["stimulus"].startswith("validate"))}
    write_json(OUT/"t4_t5_summary.json",by_type)
    print("Native parity exact for 24 archive cells × 4 windows. T4/T5:",by_type)


if __name__=="__main__":
    main()
