import numpy as np, json
g = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.npz")
print("neuron_side left/right/unknown", int((g["neuron_side"]==1).sum()), int((g["neuron_side"]==2).sum()), int((g["neuron_side"]==0).sum()))
col = g["neuron_column"]
print("with column", int((col>=0).sum()))
print("column side of col>=0: left", int((g["column_side"][col[col>=0]]==1).sum()), "right", int((g["column_side"][col[col>=0]]==2).sum()))
meta = json.load(open(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.json"))
print(meta["sign_counts"], meta["columns"], meta["neurons_with_column"])
