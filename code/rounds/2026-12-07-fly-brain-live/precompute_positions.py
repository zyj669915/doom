"""Per-neuron 3D centroids from the official syn-points table.

The MaleCNS release ships synapse coordinates but no soma coordinates, so the
centroid of a neuron's synapse cloud is the most faithful position we can get
without fabricating one. Run with the anaconda interpreter (has pyarrow):

    D:\\anaconda\\python.exe -B precompute_positions.py
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

SYN = Path(r"D:\fly\connectome_raw\syn-points-male-cns-v1.0-minconf-0.5.feather")
GRAPH = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")
OUT = Path(__file__).resolve().parent / "data" / "brain_positions.npz"


def main():
    graph = np.load(GRAPH, allow_pickle=True)
    ids = graph["ids"].astype(np.int64)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    n = len(ids)
    acc = np.zeros((n, 3), np.float64)
    count = np.zeros(n, np.int64)

    reader = pa.ipc.open_file(str(SYN))
    total = reader.num_record_batches
    for i in range(total):
        batch = reader.get_batch(i)
        body = batch.column("body").to_numpy()
        pos = np.stack([batch.column(a).to_numpy() for a in ("x", "y", "z")], axis=1).astype(np.float64)
        idx = np.searchsorted(sorted_ids, body)
        idx = np.clip(idx, 0, n - 1)
        ok = sorted_ids[idx] == body
        if not ok.any():
            continue
        idx = idx[ok]
        pos = pos[ok]
        # bincount per axis avoids the slow np.add.at path
        for a in range(3):
            acc[:, a] += np.bincount(idx, weights=pos[:, a], minlength=n)
        count += np.bincount(idx, minlength=n)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{total} batches, {count.sum():,} points mapped", flush=True)

    have = count > 0
    xyz = np.full((n, 3), np.nan, np.float32)
    xyz[have] = (acc[have] / count[have, None]) / 1000.0  # nm -> um
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, ids=ids, xyz=xyz, counts=count,
                        superclass=graph["superclass"], retina=graph["retina"], lamina=graph["lamina"])
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB); "
          f"{int(have.sum())}/{n} neurons positioned, median synapses {int(np.median(count[have]))}")


if __name__ == "__main__":
    sys.exit(main())