import numpy as np, json, re
m = json.load(open(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.json"))
z = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.npz")
# r4 json does not include strings; load from npz? type names in run_hybrid rebuild. use annotations + neurons merge via ids
import pyarrow.feather as f
ids = z["neuron_body_id"]
ann = f.read_table(r"D:\fly\doomfly\connectome_data\malecns_v1\annotations.feather", columns=["bodyId","type"]).to_pandas().drop_duplicates("bodyId").set_index("bodyId").reindex(ids)
neu = f.read_table(r"D:\fly\doomfly\connectome_data\malecns_v1\normalized\neurons.feather", columns=["source_id","cell_type"]).to_pandas().drop_duplicates("source_id").set_index("source_id").reindex(ids)
ct = ann["type"].astype(object).where(ann["type"].notna(), neu["cell_type"]).fillna("unknown").astype(str).to_numpy()
for pat in ("VPN","LC10","DNa02","DNp20","AOTU"):
    hit = np.flatnonzero(np.array([t.startswith(pat) for t in ct]))
    sides = z["neuron_side"][hit]
    print(pat, len(hit), "L/R", int((sides==1).sum()), int((sides==2).sum()), "cols>=0", int((z["neuron_column"][hit]>=0).sum()))
    # incoming edge count from graded units
    net = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\optic_lobe_net.npz", allow_pickle=True)
    nid = net["neuron"]; lut = {int(v):i for i,v in enumerate(nid) if v>=0}
    local = np.array([lut.get(int(i),-1) for i in hit])
    src, tar = net["source"], net["target"]
    inc = np.isin(tar, local[local>=0]).sum()
    print("   incoming edges from lobe", int(inc), "units with lobe presyn", int(np.isin(local[local>=0], np.unique(tar)).sum()))
