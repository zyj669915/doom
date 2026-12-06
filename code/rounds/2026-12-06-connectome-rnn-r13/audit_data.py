"""Read-only source, augmentation and eye-coverage audit for the R13 experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from controller import DEFAULT_ROOT,eye_directions,read_graph,sample_perspective,infer_l3_columns,infer_lamina_columns


def run(root):
    root=Path(root)
    a,m=read_graph(root)
    for entry in m["arrays"]:
        with (root/"compiled"/entry["file"]).open("rb") as source:
            actual=hashlib.file_digest(source,"sha256").hexdigest()
        if actual != entry["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {entry['name']}")
    directions=eye_directions(root,len(a["column_side"]))
    _,visible=sample_perspective(np.ones((480,640),np.float32),directions)
    az=np.degrees(np.arctan2(directions[:,1],directions[:,0]))
    el=np.degrees(np.arcsin(directions[:,2]))
    old=(abs(az)<=45)&(abs(el)<=np.degrees(np.arctan(480/640)))
    typ=np.asarray(m["strings"]["type"])[a["neuron_type"]]
    mapped,audit=infer_l3_columns(a,typ)
    col=np.asarray(a["neuron_column"])
    receptors={}
    for name,mask in [("R1-R6",typ=="R1-R6"),("R7",np.char.startswith(typ,"R7")&~np.char.startswith(typ,"R7R8")),("R8",np.char.startswith(typ,"R8")),("R7R8_unclear",typ=="R7R8_unclear")]:
        receptors[name]=dict(total=int(mask.sum()),mapped=int((mask&(col>=0)).sum()))
    stand=json.loads((root/"optic_lobe_r5_report.json").read_text(encoding="utf-8"))
    return dict(all_array_checksums_verified=True,arrays=len(m["arrays"]),neurons=len(a["neuron_body_id"]),
                edges=len(a["csr_indices"]),synaptic_contacts=int(a["csr_count"].sum(dtype=np.uint64)),
                receptor_labels=receptors,
                original_missing_l1_l2_l3={name:int(((typ==name)&(col<0)).sum()) for name in ("L1","L2","L3")},
                inferred_missing_l1_l2_l3={name:int(((typ==name)&(mapped<0)).sum()) for name in ("L1","L2","L3")},
                inference={k:v for k,v in audit.items() if k!="inferred_rows"},
                r5_optic_lobe=dict(units=stand["units"],real_units=stand["real_units"],
                                  stand_ins=stand["stand_ins"],photoreceptors_lit=stand["photoreceptors_lit"],
                                  stand_ins_by_type={k:v["stand_ins"] for k,v in stand["stand_in_rule"].items()}),
                vision=dict(columns=len(directions),old_angle_range_in_bounds=int(old.sum()),
                            corrected_pinhole_visible=int(visible.sum()),neutral_outside=int((~visible).sum()),
                            panorama_coverage=len(directions)),
                limitation="Synthetic R5 receptor stand-ins are a separate model, not confirmed biological nodes; R13 uses direct L1/L2/L3 input instead.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_ROOT)
    p.add_argument("--output",type=Path)
    p.add_argument("--mapping-output",type=Path,help="Optional L1/L2/L3 mapping hypotheses, never overwrites original data")
    args=p.parse_args()
    result=json.dumps(run(args.root),indent=2,allow_nan=False)
    if args.output is not None:
        with args.output.open("x",encoding="utf-8") as f:
            f.write(result+"\n")
    if args.mapping_output is not None:
        arrays,manifest=read_graph(args.root)
        types=np.asarray(manifest['strings']['type'])[arrays['neuron_type']]
        _,mapping=infer_lamina_columns(arrays,types)
        with args.mapping_output.open("x",encoding="utf-8") as f:
            json.dump(mapping,f,indent=2,allow_nan=False)
    print(result)
