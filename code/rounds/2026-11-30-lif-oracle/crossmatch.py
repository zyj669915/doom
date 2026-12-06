"""Summarize released cross-dataset annotations for the assayed types."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.feather as feather

DATA = Path(r"D:\fly\doomfly\connectome_data\malecns_v1")
RUN = Path(__file__).resolve().parent
FIELDS = ("flywireType", "hemibrainType", "mancType", "dimorphism",
          "assignedOlHex1", "assignedOlHex2")
TYPES = ("R1-R6", "L1", "L2", "L3", "Mi1", "Tm3", "T4a", "T4b", "T4c", "T4d",
         "T5a", "T5b", "T5c", "T5d", "DNa02", "DNp20", "DNpe017", "DNp09", "MDN", "MN9")


def run(output, check_limits):
    ids = np.load(DATA / "normalized/neuron_ids.npy", allow_pickle=False)
    table = feather.read_table(DATA / "annotations.feather", columns=["bodyId", "type", *FIELDS],
                               memory_map=True)
    frame = table.to_pandas().set_index("bodyId").loc[ids]
    report = {}
    for name in TYPES:
        check_limits()
        cells = frame.loc[frame.type.eq(name)]
        entries = {}
        for field in FIELDS[:4]:
            entries[field] = {str(k): int(v) for k, v in cells[field].fillna("<missing>").value_counts().items()}
        entries["n"] = len(cells)
        entries["both_hex_coords"] = int(cells[list(FIELDS[4:])].notna().all(axis=1).sum())
        entries["unique_hex_coords_both_eyes"] = int(
            len(cells[list(FIELDS[4:])].dropna().drop_duplicates()))
        report[name] = entries
    with (output / "crossmatch.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("Queried cross-dataset metadata for", len(report), "MaleCNS types")
    return 0
