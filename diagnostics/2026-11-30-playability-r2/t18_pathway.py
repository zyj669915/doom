"""T18: audit whether a non-T4/T5 target-position pathway exists in MaleCNS.

Checks real annotation names (flywireType / type / hemibrainType / synonyms)
for LC10, AOTU019, AOTU025, DNa02 and related descending cells, then measures
their real in/out connectivity in the frozen graph. Names from other datasets
are never assumed to transfer; only exact/near matches are listed.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if r"D:\fly\doomfly" not in sys.path:
    sys.path.insert(0, r"D:\fly\doomfly")

from shared import GRAPH, write_json

QUERIES = ["LC10", "AOTU019", "AOTU025", "DNa02", "DNp20", "DNp09", "DNpe017", "LC11", "LC12"]
COLS = ["flywireType", "type", "hemibrainType", "synonyms", "class", "subclass"]


def run(out, check):
    z = np.load(GRAPH)
    ids = z["ids"]
    ptr, post, weight = z["ptr"], z["post"], z["weight"]
    superclass = z["superclass"]
    ndf = pd.read_feather(r"D:\fly\doomfly\connectome_data\malecns_v1\annotations.feather")
    ndf = ndf.drop_duplicates("bodyId").set_index("bodyId")
    check()

    # Reverse queries are computed only for the selected cells to keep memory
    # low; no full edge-source array is materialised.
    outdeg = np.diff(ptr).astype(np.int32)
    indeg = np.bincount(post, minlength=len(ids))
    desc_set = np.flatnonzero(superclass == "descending_neuron")
    desc_mask = np.isin(post, desc_set)
    vp_cells = np.flatnonzero(superclass == "visual_projection")

    rows, examples = [], {}
    for q in QUERIES:
        hit_mask = np.zeros(len(ids), bool)
        for col in COLS:
            if col not in ndf.columns:
                continue
            s = ndf[col].astype(str)
            hit_mask |= s.str.contains(q, case=False, na=False).reindex(
                pd.Index(ids)).fillna(False).to_numpy()
        idx = np.flatnonzero(hit_mask)
        if len(idx) == 0:
            rows.append({"query": q, "cells": 0})
            examples[q] = []
            continue
        target_mask = np.zeros(len(ids), bool)
        target_mask[idx] = True
        in_from = np.zeros(len(ids), np.int32)
        for i in vp_cells:
            posts = post[ptr[i]:ptr[i + 1]]
            if len(posts):
                np.add.at(in_from, posts[target_mask[posts]], 1)
        out_to_desc = np.array([int(desc_mask[ptr[i]:ptr[i + 1]].sum()) for i in idx], np.int32)
        sub = ndf.reindex(pd.Index(ids[idx]))
        sides = sub["somaSide"].astype(str).value_counts().to_dict()
        scs = sub["superclass"].astype(str).value_counts().to_dict()
        rows.append({"query": q, "cells": int(len(idx)),
                     "sides": ";".join(f"{k}:{v}" for k, v in sides.items()),
                     "superclasses": ";".join(f"{k}:{v}" for k, v in scs.items()),
                     "mean_outdeg": round(float(outdeg[idx].mean()), 1),
                     "mean_indeg": round(float(indeg[idx].mean()), 1),
                     "mean_in_from_vp": round(float(in_from[idx].mean()), 1),
                     "mean_out_to_desc": round(float(out_to_desc.mean()), 1),
                     "types": ";".join(sub["type"].astype(str).value_counts().head(5).index.tolist())})
        examples[q] = [{"index": int(idx[k]), "id": str(ids[idx[k]]),
                        "type": str(ndf.at[ids[idx[k]], "type"]) if ids[idx[k]] in ndf.index else "",
                        "flywireType": str(ndf.at[ids[idx[k]], "flywireType"]) if ids[idx[k]] in ndf.index else "",
                        "superclass": str(superclass[idx[k]]), "outdeg": int(outdeg[idx[k]]),
                        "indeg": int(indeg[idx[k]]), "in_from_vp": int(in_from[idx[k]]),
                        "out_to_desc": int(out_to_desc[k])} for k in range(min(10, len(idx)))]

    with (out / "pathway_audit.csv").open("x", newline="", encoding="utf-8") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    write_json(out / "pathway_audit.json", {"queries": QUERIES, "rows": rows, "examples": examples,
                                            "note": "annotation-name matches only; activity not implied"})
    print(rows, flush=True)

