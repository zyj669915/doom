"""Run one diagnostic job with the archived resource gate and monitor."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
from legacy_resources import MemoryMonitor, gate

JOBS = {"solver": (0.5, 0.75, 120), "smoke": (1.5, 2.0, 120),
        "assets": (1.5, 2.0, 120), "replay": (1.5, 2.0, 240),
        "csr": (1.5, 2.0, 120), "crossmatch": (0.5, 0.75, 60)}
GIB = 1024 ** 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=JOBS)
    parser.add_argument("--out", type=Path, default=RUN)
    args = parser.parse_args()
    job = args.job
    out = args.out.resolve()
    if not out.is_relative_to(RUN) or not out.is_dir():
        parser.error("output must be an existing directory within the diagnostic run")
    ram, commit, seconds = JOBS[job]
    started = time.perf_counter()
    result = gate(ram, commit)
    with (out / f"{job}_gate.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if not result["allowed"]:
        print("BLOCKED: resource gate rejected", result["errors"], flush=True)
        return 2
    os.environ["NUMBA_CACHE_DIR"] = str(RUN / "numba_cache")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["ARROW_NUM_THREADS"] = "1"
    os.chdir(out)
    monitor = MemoryMonitor(out / f"{job}_resource_trace.json")

    def check_limits():
        report = monitor.report
        if monitor.stop_requested:
            raise RuntimeError("resource monitor requested stop")
        if time.perf_counter() - started > seconds:
            raise TimeoutError(f"{job} exceeded {seconds} s wall budget")
        if (report["peak_tree_rss_bytes"] > ram * GIB
                or report["peak_tree_private_commit_bytes"] > commit * GIB):
            raise MemoryError(f"{job} exceeded monitored RAM/commit budget")

    with monitor:
        check_limits()
        if job == "solver":
            from solver_oracle import run
        elif job == "assets":
            from asset_audit import run
        elif job == "csr":
            from csr_check import run
        elif job == "crossmatch":
            from crossmatch import run
        elif job == "replay":
            from replay_probe import run
        else:
            from smoke import run
        code = run(out, check_limits)
        check_limits()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
