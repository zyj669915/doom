"""Use the previous run's resource gate for bounded diagnostic jobs."""
import argparse
from datetime import datetime, timezone
import importlib
import os
from pathlib import Path
import sys
import time

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
from legacy_resources import MemoryMonitor, gate
from prepare_copies import CONFIG, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=CONFIG["resource_budgets"])
    parser.add_argument("--out", type=Path, default=RUN)
    arg = parser.parse_args()
    out = arg.out.resolve()
    if not out.is_relative_to(RUN) or not out.is_dir():
        parser.error("--out must be an existing directory within the run")
    started = time.monotonic()
    ram, commit, seconds = CONFIG["resource_budgets"][arg.job]
    if arg.job == "replay":
        prior = out / "replay_attempt1" / "replay_resource_trace.json"
        if prior.is_file():
            import json
            old_start = datetime.fromisoformat(json.loads(prior.read_text(encoding="utf-8"))["started_at_utc"])
            seconds -= (datetime.now(timezone.utc) - old_start).total_seconds()
            print(f"Replay wall time remaining from first attempt: {seconds:.1f} s", flush=True)
            if seconds <= 0:
                print("BLOCKED: original 15-minute replay budget expired", flush=True)
                return 2
    result = gate(ram, commit)
    write_json(out / f"{arg.job}_gate.json", result)
    if not result["allowed"]:
        print("BLOCKED: resource gate rejected", result["errors"], flush=True)
        return 2
    os.environ["NUMBA_CACHE_DIR"] = str(out / "numba_cache")
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "ARROW_NUM_THREADS"):
        os.environ[k] = "1"
    os.chdir(out)
    monitor = MemoryMonitor(out / f"{arg.job}_resource_trace.json")

    def check():
        report = monitor.report
        if monitor.stop_requested:
            codes = ",".join(report.get("stop_codes") or []) or "UNSPECIFIED"
            raise RuntimeError(f"resource monitor requested stop: code={codes}")
        if not monitor.thread_alive:
            raise RuntimeError("resource monitor sampling thread is not alive")
        if time.monotonic() - started > seconds:
            raise TimeoutError(f"{arg.job} exceeded {seconds} s")
        if report["peak_tree_rss_bytes"] > ram * 1024 ** 3:
            raise MemoryError("working set exceeded recorded budget")
        if report["peak_tree_private_commit_bytes"] > commit * 1024 ** 3:
            raise MemoryError("private commit exceeded recorded budget")

    with monitor:
        check()
        module = importlib.import_module({"oracle": "oracle_regression", "factorial": "factorial",
                                          "factorial_short": "factorial_short", "mapping": "column_mapping", "replay": "column_replay"}[arg.job])
        ans = module.run(out, check)
        check()
    final = monitor.report
    print(f"monitor summary: samples={final['sample_count']} "
          f"write_attempts={final['write_publish_attempts']} "
          f"recovered_retries={len(final['write_retry_events'])} "
          f"write_failures={len(final['write_errors'])} "
          f"stop={final['stop_requested']} codes={final['stop_codes']}", flush=True)
    return ans


if __name__ == "__main__":
    raise SystemExit(main())


