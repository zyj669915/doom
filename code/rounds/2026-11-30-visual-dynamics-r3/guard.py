"""Use inherited resource protection for all isolated execution jobs."""
import importlib
import os
from pathlib import Path
import sys
import time

HOME_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME_DIR))
from legacy_resources import gate
from resource_monitor import SnapshotMonitor
from shared import write_json

BUDGETS = {"t22_working_point": (1.5, 2, 420), "t23_local": (1.5, 2, 240), "t24_calibration": (1.5, 2, 240), "t25_hybrid": (1.5, 2, 240), "t26_information": (1.5, 2, 180), "t27_actuator": (1.5, 2, 300)}


def main():
    job = sys.argv[1]
    ram, commit, limit = BUDGETS[job]
    now = time.monotonic()
    out = HOME_DIR / "runs" / job
    out.mkdir(parents=True, exist_ok=False)
    tested = gate(ram, commit)
    write_json(out / "gate.json", tested)
    if not tested["allowed"]:
        print("BLOCKED", job, tested["errors"], flush=True)
        return 2
    os.environ["NUMBA_CACHE_DIR"] = str(HOME_DIR / "numba_cache")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "ARROW_NUM_THREADS"):
        os.environ[name] = "1"
    os.chdir(out)
    monitor = SnapshotMonitor(out / "resource.json")

    def check():
        if monitor.stop_requested:
            raise RuntimeError(f"Resource monitor stopped {job}: {monitor.report['safety_stop_reasons']}")
        if time.monotonic() - now >= limit:
            raise TimeoutError(f"{job} exceeded {limit} s")
        row = monitor.report
        if row["peak_tree_rss_bytes"] > ram * 1024 ** 3 or row["peak_tree_private_commit_bytes"] > commit * 1024 ** 3:
            raise MemoryError(f"{job} exceeded recorded memory budget")

    status = "FAILED"
    try:
        with monitor:
            check()
            importlib.import_module(job).run(out, check)
            check()
        check()
        status = "COMPLETED"
    finally:
        write_json(out / "process.json", {"job": job, "status": status, "elapsed_s": time.monotonic() - now,
                                          "budget": [ram, commit, limit], "monitor": monitor.report})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






