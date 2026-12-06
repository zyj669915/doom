"""Verify the run's reported findings against raw traces, without rerunning."""
import csv
import json
from pathlib import Path
import sys


def read(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def verify(root):
    solver = read(root, "solver_summary.json")
    assert (solver["status_A"], solver["status_B"]) == ("FAIL", "PASS")
    assert len(solver["results"]) == 30 and not solver["tests_skipped"]
    assert sum(x["A"]["status"] == "FAIL" for x in solver["results"]) == 18
    assert all(x["B"]["status"] == "PASS" and x["B_batch_matches_ticks"] for x in solver["results"])
    assert all(x["status"] == "PASS" for x in solver["dt_convergence"].values())
    target_trace = {}
    with (root / "solver_trace.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row["case"], row["dt_ms"], row["tick"]) == ("inactive_suprathreshold", "0.1", "0"):
                target_trace[row["mode"]] = row
    assert set(target_trace) == {"A", "B", "C"}
    assert float(target_trace["A"]["v_mv"]) == -52.0 and target_trace["A"]["active_flag"] == "0"
    assert float(target_trace["C"]["v_mv"]) > -51.851 and target_trace["B"]["active_flag"] == "1"
    assert abs(float(target_trace["A"]["v_mv"]) - float(target_trace["C"]["v_mv"])) > .149

    assets = read(root, "asset_audit.json")
    assert all(assets["matching"].values()) and all(assets["source_loaded_hash_matches_lock"].values())
    csr = read(root, "csr_check.json")
    assert csr["status"] == "PASS" and all(x["match"] for x in csr["snapshot_hashes"].values())
    assert assets["graph"]["unknown_sign_neurons"] == 3718
    assert assets["graph"]["self_edges"] == 101 and assets["normalized"]["edges"] == 25582938
    assert len(read(root, "crossmatch.json")) == 20
    with (root / "live_smoke.csv").open(newline="", encoding="utf-8") as f:
        assert [r["tick"] for r in csv.DictReader(f)] == ["1", "2"]

    replay = read(root, "propagation_summary.json")
    assert replay["status"] == "PASS" and replay["ordinary_a_b_hash_match"]
    raw = {}
    with (root / "propagation.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw[row["run"], row["layer"], row["frame"]] = row
            assert float(row["nonfinite_fraction"]) == 0.0
    for frame in map(str, range(8)):
        for pattern in ("black", "gray", "right", "left", "shuffle"):
            name = f"B_1_{pattern}"
            r1 = raw[name, "R1_R6_mapped", frame]
            assert (r1["active_count"], r1["spiking_count"]) == ("3335", "0")
            for layer in ("L1", "L2", "L3", "Mi1", "Tm3", "T4", "T5",
                          "visual_projection", "descending", "vnc_intrinsic", "vnc_motor"):
                x, y = raw[name, layer, frame], raw["B_1_black", layer, frame]
                assert all(x[k] == y[k] for k in ("v_mean_mv", "net_g_mean_mv", "spikes",
                           "accepted_e_sum_eq_mv", "accepted_i_abs_sum_eq_mv",
                           "fixed_turn", "fixed_forward", "fixed_attack"))
    for pattern, expected in (("right", 220116), ("left", 220060)):
        label = f"B_20_{pattern}"
        assert sum(int(raw[label, "R1_R6_mapped", str(i)]["spikes"]) for i in range(8)) == expected
        for layer in ("Mi1", "Tm3", "T4", "T5"):
            assert all(raw[label, layer, str(i)]["spikes"] == "0" for i in range(8))
    assert raw["pulse_late_target", "vnc_motor", "0"]["spikes"] == "10"
    assert raw["pulse_late_matched", "vnc_motor", "0"]["spikes"] == "426"
    for job in ("solver", "assets", "smoke", "replay", "csr", "crossmatch"):
        gate, mon = read(root, f"{job}_gate.json"), read(root, f"{job}_resource_trace.json")
        assert gate["allowed"] and not mon["stop_requested"] and mon["finished_at_utc"]
    print("PASS: solver, provenance, smoke, phase-C trace, and resource log assertions")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
