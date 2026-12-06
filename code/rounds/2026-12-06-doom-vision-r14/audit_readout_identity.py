"""Audit: what are the 708 readout cells, and do the manifest's named readouts exist?

Read-only. Uses anaconda python (pyarrow) because it can read the annotation feather.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

ROOT = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1")
ANN = Path(r"D:\fly\data\body-annotations-male-cns-v1.0-minconf-0.5.feather")


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    z = np.load(ROOT / "graph.npz", allow_pickle=False)
    ids = z["ids"]
    sc = z["superclass"]

    t = feather.read_table(ANN, columns=["bodyId", "type", "superclass", "somaSide",
                                         "hemibrainType", "flywireType"])
    body = t.column("bodyId").to_pylist()
    typ = t.column("type").to_pylist()
    sup = t.column("superclass").to_pylist()

    lut = {int(b): (ty or "?", su or "?") for b, ty, su in zip(body, typ, sup)}
    print("annotation rows:", len(lut))

    cell_type = [lut.get(int(i), ("?", "?"))[0] for i in ids]
    cell_sup = [lut.get(int(i), ("?", "?"))[1] for i in ids]
    missing = sum(1 for i in ids if int(i) not in lut)
    print("graph neurons without annotation:", missing)

    print("\nsuperclass in graph:", Counter(sc).most_common())
    print("superclass in annotation:", Counter(cell_sup).most_common(8))

    motors = np.flatnonzero(sc == "vnc_motor")
    dn = np.flatnonzero(sc == "descending_neuron")
    print(f"\n=== vnc_motor pool: {len(motors)} ===")
    mt = Counter(cell_type[i] for i in motors)
    print("distinct types:", len(mt))
    for k, v in mt.most_common(25):
        print(f"  {k:>14}  {v}")

    print(f"\n=== descending_neuron pool: {len(dn)} ===")
    dt = Counter(cell_type[i] for i in dn)
    print("distinct types:", len(dt))
    fam = Counter()
    for k, v in dt.items():
        fam[k[:3]] += v
    print("families:", sorted(fam.items(), key=lambda x: -x[1]))

    print("\n=== manifest-declared readouts, do they exist? ===")
    ro = Counter(r["type"] for r in manifest.get("readouts", []))
    for name, cnt in ro.items():
        idx = np.flatnonzero(np.array(cell_type) == name)
        print(f"  {name:>10}: manifest says {cnt}, found in graph {len(idx)}, "
              f"in vnc_motor {int(np.isin(idx, motors).sum())}, "
              f"in DN {int(np.isin(idx, dn).sum())}")

    print("\n=== are the declared readouts inside our 708? ===")
    names = set(ro)
    inside = [i for i in motors if cell_type[i] in names]
    print("named readout cells inside the 708-pool:", len(inside))
    print("708-pool types starting with MN:", sum(v for k, v in mt.items() if k.startswith("MN")))
    print("708-pool distinct types sample:", [k for k, _ in mt.most_common(12)])
    print("\nmotor_interface text:\n ", manifest.get("motor_interface"))


if __name__ == "__main__":
    main()