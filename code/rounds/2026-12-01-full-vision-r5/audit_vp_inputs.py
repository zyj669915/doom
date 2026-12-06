import numpy as np, json, pyarrow.feather as f
z = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.npz")
net = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\optic_lobe_net.npz", allow_pickle=True)
lobe = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\hybrid_runs\grey_60f_b100_spikes.npz")
ids = z["neuron_body_id"]; names = np.array(json.loads(open(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.json").read())["strings"]["type"], dtype=object) if False else None
meta = json.load(open(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.json")) if False else None
print("keys", net.files)
print("lobe units", len(net["unit_class"]), "neuron", len(net["neuron"]))
print("classes sample", net["classes"][:10])
# side distribution for graded units using their real neuron
ns = z["neuron_side"]; nid = net["neuron"]; real = nid >= 0
s = ns[nid[real]]
print("graded real units side", int((s==1).sum()), int((s==2).sum()), "standin", int((~real).sum()))
