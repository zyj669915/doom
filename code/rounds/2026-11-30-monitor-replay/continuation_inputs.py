"""Read the sealed prior run and reuse only a validated static capture."""
import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
PRIOR = RUN.parent / "2026-11-30-column-replay"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locked_inputs():
    old = read(PRIOR / "manifest.json")
    copied = ["config.json", "column_mapping.json", "oracle_regression.json", "factorial_summary.json",
              "prepare_copies.py", "factorial.py", "legacy_resources.py"]
    copied += [str(p.relative_to(RUN)) for p in (RUN / "copies/arm_D/live").glob("*.py")]
    hashes = old["artifacts_sha256"]
    for name in copied:
        assert sha(RUN / name) == hashes[name], name
    for name, meta in old["source_hashes"].items():
        assert sha(Path(name)) == meta["sha256"], name
    graph = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz")
    assert sha(graph) == old["protected_data"][str(graph)]["sha256"]
    mapping = read(RUN / "column_mapping.json")
    heldout = sorted({tuple(c["hex"]) for b in mapping["blocks"] if b["split"] == "heldout"
                      for c in b["columns"]})
    assert heldout == [(10, 22), (11, 23), (27, 31), (27, 32)]
    return {"prior_manifest_sha256": sha(PRIOR / "manifest.json"), "config_sha256": hashes["config.json"],
            "column_mapping_sha256": hashes["column_mapping.json"], "heldout_hex": heldout,
            "graph_sha256": old["protected_data"][str(graph)]["sha256"]}


def load_static(cert, frame_hashes, layout):
    origin = PRIOR / "replay_attempt1"
    raw = origin / "replay_raw"
    previous = read(origin / "replay_summary.json")
    old = read(PRIOR / "manifest.json")["artifacts_sha256"]
    for name in (origin / "replay_summary.json", raw / "input_layout.npz", raw / "static_gray_capture.npz"):
        assert sha(name) == old[str(name.relative_to(PRIOR))], str(name)
    assert previous["natural_comparisons"]["static_gray"]["pass"]
    for field in ("warm_state_sha256", "shuffle_hash", "seed"):
        assert cert[field] == previous[field], field
    assert frame_hashes == previous["stimuli"]["static_gray"]["frame_sha256"]
    with np.load(raw / "input_layout.npz", allow_pickle=False) as earlier, np.load(layout, allow_pickle=False) as current:
        assert set(earlier.files) == set(current.files)
        for k in current.files:
            assert np.array_equal(earlier[k], current[k]), k
    with np.load(raw / "static_gray_capture.npz", allow_pickle=False) as prev:
        data = {k: prev[k] for k in prev.files}
    return data, {"path": str(raw / "static_gray_capture.npz"),
                  "sha256": old[str((raw / "static_gray_capture.npz").relative_to(PRIOR))],
                  "parent_warm_state_sha256": previous["warm_state_sha256"],
                  "layout_verified": True, "frames_verified": True}
