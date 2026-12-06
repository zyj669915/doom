import numpy as np, json
z = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.npz")
net = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\optic_lobe_net.npz", allow_pickle=True)
nid = net["neuron"]; lut = {int(v):i for i,v in enumerate(nid) if v>=0}
ptr = z["csr_indptr"]; post = z["csr_indices"]; cnt = z["csr_count"]
# edges out of graded units to non-graded
gset = np.unique(nid[nid>=0])
outs = []
for u in gset[:0]:
    pass
# vectorized: build mask of pre in gset
pre = np.repeat(np.arange(len(ptr)-1), np.diff(ptr))
mask = np.isin(pre, gset) & ~np.isin(post, gset)
bpost = post[mask]; bcount = cnt[mask]
sup_names = json.load(open(r"D:\doom\diagnostics\2026-12-01-full-vision-r5\supers.json")) if False else None
import pyarrow.feather as f
# superclass from graph npz mapping strings unknown; use normalized neurons superclass
ids = z["neuron_body_id"]
neu = f.read_table(r"D:\fly\doomfly\connectome_data\malecns_v1\normalized\neurons.feather", columns=["source_id","superclass","cell_type"]).to_pandas().drop_duplicates("source_id").set_index("source_id").reindex(ids)
sup = neu["superclass"].fillna("unknown").astype(str).to_numpy()
uniq, inv = np.unique(sup[bpost], return_inverse=True)
tot = np.bincount(inv, weights=bcount)
print("bridge edges", int(mask.sum()), "synapses", int(bcount.sum()))
for i,u in enumerate(uniq):
    print(u, int(tot[i]))
print("bridge target neuron sides L/R/M", int((z["neuron_side"][bpost]==1).sum()), int((z["neuron_side"][bpost]==2).sum()), int((z["neuron_side"][bpost]==3).sum()))

