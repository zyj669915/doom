"""Run one locked replay under the verified snapshot monitor and legacy gate."""
import json
import os
from pathlib import Path
import sys
import time

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
from legacy_resources import gate
from prepare_copies import CONFIG, write_json
from resource_monitor import SnapshotMonitor


def main():
    qualified = json.loads((RUN / "monitor_tests.json").read_text(encoding="utf-8"))
    if qualified["status"] != "VERIFIED":
        print("STOPPED: resource monitor qualification failed.", flush=True)
        return 2
    # Exclusive admission record prevents a second scientific launch in this run.
    ram, commit, limit = CONFIG["resource_budgets"]["replay"]
    started = time.monotonic()
    admission = gate(ram, commit)
    write_json(RUN / "replay_gate.json", admission)
    if not admission["allowed"]:
        print("STOPPED: legacy resource gate rejected admission.", flush=True)
        return 2
    os.chdir(RUN)
    os.environ["NUMBA_CACHE_DIR"] = str(RUN / "numba_cache")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "ARROW_NUM_THREADS"):
        os.environ[k] = "1"
    mon = SnapshotMonitor(RUN / "replay_resource_trace.json")

    def check():
        if mon.stop_requested:
            raise RuntimeError(f"Resource monitor stopped experiment: {mon.report['safety_stop_reasons']}")
        if time.monotonic() - started >= limit:
            raise TimeoutError(f"Replay exceeded {limit} seconds.")
        report = mon.report
        if report["peak_tree_rss_bytes"] > ram * 1024 ** 3:
            raise MemoryError("Working set exceeded recorded budget.")
        if report["peak_tree_private_commit_bytes"] > commit * 1024 ** 3:
            raise MemoryError("Private commit exceeded recorded budget.")

    result = None
    try:
        with mon:
            check()
            from continuation_inputs import locked_inputs
            write_json(RUN / "locked_inputs.json", locked_inputs())
            check()
            import column_replay
            result = column_replay.run(RUN, check)
            check()
        check()
    finally:
        write_json(RUN / "replay_process_status.json",
                   {"routine_exit_code": result, "elapsed_wall_s": time.monotonic() - started,
                    "monitor": mon.report})
    return result


if __name__ == "__main__":
    raise SystemExit(main())

