"""Recheck the actual source copies against independent Brian2 fixtures."""
import csv
from pathlib import Path
import sys

import numpy as np

from prepare_copies import CONFIG, OLD, load_arm, write_json

sys.path.insert(0, str(OLD))
from solver_oracle import Case, compare, drives, reference, test_cases, write_rows


def micrograph(case, path):
    edges = sorted(case.edges, key=lambda e: e[0])
    pre = np.asarray([i for i, _, _ in edges], dtype=np.int64)
    np.savez(path, ptr=np.r_[0, np.cumsum(np.bincount(pre, minlength=case.n))].astype("i8"),
             post=np.asarray([j for _, j, _ in edges], dtype="i4"),
             weight=np.asarray([w for _, _, w in edges], dtype="f4"),
             ids=np.arange(case.n, dtype="i8"), retina=np.empty(0, dtype="i4"),
             uv=np.empty((0, 2), dtype="f4"), lamina=np.asarray(case.active, dtype="i4"),
             sugar=np.empty(0, dtype="i4"), superclass=np.repeat("micro", case.n))


def step_case(case, brain_type, path, dt):
    brain = brain_type(path, dt)
    brain.v[:], brain.g[:] = case.initial_state()
    current = drives(case, dt)
    empty = np.empty(0, dtype=np.float32)
    result = {key: [] for key in ("v", "g", "spikes", "refractory", "flags", "queue")}
    for drive in current:
        brain.clear_stim()
        nonzero = np.flatnonzero(drive)
        if len(nonzero):
            brain.add_stim(nonzero, drive[nonzero])
        spike, _ = brain.step(empty, dt, lamina_bias=0)
        for key, val in (("v", brain.v), ("g", brain.g), ("spikes", spike),
                         ("refractory", brain.refractory), ("flags", brain.active_flag)):
            result[key].append(val.copy())
        pending = []
        for due in range(brain.cursor, brain.cursor + round(1.8 / dt)):
            slot = due % len(brain.queue)
            pending.extend((due, int(i)) for i in brain.queue[slot, :brain.queue_count[slot]])
        result["queue"].append(tuple(sorted(pending)))
    return {k: (v if k == "queue" else np.asarray(v)) for k, v in result.items()} | {"drive": current}


def equal(a, b):
    return a["queue"] == b["queue"] and all(np.array_equal(a[k], b[k])
                                              for k in a if k != "queue")


def run(out, check):
    dt = CONFIG["dt_ms"]
    from solver_oracle import TOL
    assert TOL == CONFIG["oracle_atol_mv"]
    brain_types = {a: load_arm(a, "brain").StimBrain for a in CONFIG["arm_fixes"]}
    fixture_dir = out / "oracle_graphs"
    fixture_dir.mkdir(exist_ok=False)
    boundary = Case("negative_release_restart", "validation", 1,
                    ((5, ()), (10, ((0, -10),)), (15, ()), (25, ((0, 30),)),
                     (12, ()), (10, ((0, -10),)), (15, ()), (15, ((0, 30),))))
    cases = test_cases()
    first_holdout = next(i for i, case in enumerate(cases) if case.split == "test")
    cases.insert(first_holdout, boundary)
    comparisons = []
    with (out / "oracle_trace.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "split", "seed", "dt_ms", "mode", "tick", "event_time_ms",
                         "sample_end_ms", "cell", "drive_equiv_mv", "v_mv", "g_mv", "spike",
                         "refractory_ticks", "active_flag", "pending_due_tick_source"])
        for case in cases:
            check()
            path = fixture_dir / f"{case.name}.npz"
            micrograph(case, path)
            ref = reference(case, dt)
            actual = {a: step_case(case, cls, path, dt) for a, cls in brain_types.items()}
            compare_arms = {a: compare(res, ref) for a, res in actual.items()}
            entry = {"case": case.name, "split": case.split, "comparisons": compare_arms,
                     "AB_exact": equal(actual["A"], actual["B"]),
                     "CD_exact": equal(actual["C"], actual["D"])}
            comparisons.append(entry)
            write_rows(writer, case, dt, actual | {"reference": ref})
            f.flush()
            print(case.name, *(x["status"] for x in compare_arms.values()), flush=True)
    isolated = next(x for x in comparisons if x["case"] == "inactive_suprathreshold")
    pass_test = all(x["AB_exact"] and x["CD_exact"] and x["comparisons"]["D"]["status"] == "PASS"
                    for x in comparisons) and isolated["comparisons"]["A"]["status"] == "FAIL"
    write_json(out / "oracle_regression.json", {"status": "PASS" if pass_test else "FAILED",
                                               "atol_mv": TOL, "dt_ms": dt, "cases": comparisons})
    return 0 if pass_test else 3
