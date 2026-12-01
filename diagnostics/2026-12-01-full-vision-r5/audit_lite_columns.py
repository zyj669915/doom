import numpy as np, json
p = r"D:\doom\diagnostics\2026-12-01-external-model-r4\optic_lobe_net.npz"
z = np.load(p, allow_pickle=True)
col = z["input_column"]; lit = z["input_neuron"]; column = z["column"]
g = np.load(r"D:\doom\diagnostics\2026-12-01-external-model-r4\r4_lite_graph.npz")
side = g["column_side"]
print("columns", len(side), "left", int((side==1).sum()), "right", int((side==2).sum()))
print("lit photoreceptors", len(lit), "left-lit", int((side[col]==1).sum()), "right-lit", int((side[col]==2).sum()))
print("units per side: left", int((side[column]==1).sum()), "right", int((side[column]==2).sum()))
print("lit units: left", int((side[col]==1).sum()), "right", int((side[col]==2).sum()))
# per type counts in lobe
cls = z["classes"]; uc = z["unit_class"]
import collections
types = [cls[i] for i in uc]
for t in ("R1-R6","L1","L2","T4a","T5d","Mi1","Tm1","CT1"):
    print(t, sum(1 for x in types if x==t))
