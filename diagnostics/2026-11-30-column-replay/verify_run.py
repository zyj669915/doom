"""Read-only checks of regression, mapping, and replay artifact invariants."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_copies import OLD, RUN


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    baseline = read(OLD, "baseline_manifest.json")["diagnostic_artifact_sha256"]
    for name, h in baseline.items():
        assert sha(OLD / name) == h
    old_files = {str(f.relative_to(OLD)) for f in OLD.rglob("*") if f.is_file()}
    assert old_files == baseline.keys() | {"baseline_manifest.json"}
    oracle = read(root, "oracle_regression.json")
    assert oracle["status"] == "PASS" and oracle["atol_mv"] == 0.002 and len(oracle["cases"]) == 16
    assert all(row["AB_exact"] and row["CD_exact"] and row["comparisons"]["D"]["status"] == "PASS"
               for row in oracle["cases"])
    f = read(root, "factorial_summary.json")
    assert f["status"] == "PASS" and all(f["checks"].values())
    with (root / "factorial_results.csv").open(newline="", encoding="utf-8") as file:
        factorial_rows = list(csv.DictReader(file))
    assert {r["arm"] for r in factorial_rows} == set("ABCD")
    assert f["condition_totals"]["A_archive_bright"]["total_retina_spikes"] == 0
    assert f["condition_totals"]["B_archive_bright"]["max_frame_spiking_retina"] == 3335
    assert "TimeoutError: factorial exceeded 360 s" in (root / "factorial.log").read_text(
              encoding="utf-8", errors="replace")
    m = read(root, "column_mapping.json")
    assert m["status"] == "PASS"
    assert [x["split"] for x in m["blocks"]] == ["calibration", "validation", "heldout", "heldout"]
    assert all(len(x["columns"]) == 4 for x in m["blocks"])
    summary = read(root, "replay_summary.json")
    assert summary["status"] == "UNVERIFIED" and summary["positive_control"]["status"] == "VERIFIED"
    assert summary["motion_windows_executed"] == 0 and summary["anatomical_holdout_pairs"] == 4
    assert summary["first_attempt"]["natural_parity"]["pass"]
    assert summary["static_gray"]["by_type"]["mi1"]["with_l1_events"] == 14
    assert summary["static_gray"]["by_type"]["tm3"]["with_l1_events"] == 16
    old_capture = root / "replay_attempt1" / "replay_raw" / "static_gray_capture.npz"
    with np.load(old_capture, allow_pickle=False) as a:
        assert a["state"].shape == (8000, 32, 3) and int(a["l1"].sum()) == 908
    with np.load(root / "replay_raw" / "instrument_E.npz", allow_pickle=False) as e:
        assert np.flatnonzero(e["l1"][:, 0]).tolist() == [18]
        err = np.abs(e["production_state"][:, :, 0] - e["analytic_v"]).max()
        assert err < 0.002
    with (root / "replay_results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 46
    assert sum(x["status"] == "VERIFIED" for x in rows) == 34
    assert sum(x["status"] == "UNVERIFIED" for x in rows) == 12
    assert not list((root / "replay_raw").glob("*right*"))
    for j in ("oracle", "factorial", "factorial_short", "mapping", "replay"):
        assert read(root, f"{j}_gate.json")["allowed"]
        mon = read(root, f"{j}_resource_trace.json")
        assert mon["finished_at_utc"] and mon["stop_requested"] == (j == "replay")
    print("PASS: historical hashes, oracle, four-arm factorial, static/positive replay evidence and enforced resource stop")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else RUN)


