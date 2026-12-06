"""Fail-closed supervisor for one R6 Linux process group."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def number(path):
    return Path(path).read_text().strip()


def gpu_query(args):
    result = subprocess.run(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=4, check=True,
    )
    return [line.split(", ") for line in result.stdout.strip().splitlines()]


def sample(where, previous_cpu):
    gpu, = gpu_query(["-i", "0", "--query-gpu=memory.free,memory.used,utilization.gpu"])
    jobs = gpu_query(["-i", "0", "--query-compute-apps=pid,used_gpu_memory"])
    memory = next(line for line in number("/proc/meminfo").splitlines()
                  if line.startswith("MemAvailable:"))
    mem_mib = int(memory.split()[1]) // 1024
    cap = number("/sys/fs/cgroup/memory.max")
    if cap != "max":
        mem_mib = min(mem_mib, (int(cap) - int(number("/sys/fs/cgroup/memory.current"))) // 2**20)
    cpu = list(map(int, number("/proc/stat").splitlines()[0].split()[1:9]))
    total, idle = sum(cpu), cpu[3] + cpu[4]
    utilization = None if previous_cpu is None else 100 * (
        1 - (idle - previous_cpu[1]) / max(1, total - previous_cpu[0])
    )
    result = dict(free_gpu_mib=int(gpu[0]), used_gpu_mib=int(gpu[1]),
                  gpu_percent=int(gpu[2]), gpu_jobs=jobs,
                  available_ram_mib=mem_mib, cpu_percent=utilization,
                  load_1m=os.getloadavg()[0], free_disk_gib=shutil.disk_usage(where).free / 2**30)
    return result, (total, idle)


def stop_reason(state):
    if state["free_gpu_mib"] < 16384:
        return "shared GPU reserve below 16 GiB"
    if state["available_ram_mib"] < 8192:
        return "available RAM below 8 GiB"
    if state["free_disk_gib"] < 20:
        return "available disk below 20 GiB"
    return None


def guard(log, command, seconds, sample_resources=sample, period=2):
    process = None
    start = time.monotonic()
    cpu = None
    saturated = 0
    state = None

    def record(event, **detail):
        log.write(json.dumps(dict(event=event, elapsed_s=time.monotonic() - start, **detail)) + "\n")
        log.flush()

    def interrupted(signum, frame):
        raise InterruptedError(f"supervisor signal {signum}")

    old_handlers = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while True:
            state, cpu = sample_resources(Path(log.name).parent, cpu)
            record("sample", **state)
            if reason := stop_reason(state):
                raise RuntimeError(reason)
            busy = state["cpu_percent"] is not None and state["cpu_percent"] >= 95
            saturated = saturated + 1 if busy else 0
            if saturated >= 6:
                raise RuntimeError("host CPU >=95% for six samples")
            if time.monotonic() - start >= seconds:
                raise TimeoutError("stage wall-clock limit")
            if process is None:
                process = subprocess.Popen(command, start_new_session=True)
                record("start", pid=process.pid, command=command)
            try:
                status = process.wait(timeout=period)
            except subprocess.TimeoutExpired:
                continue
            record("exit", status=status)
            return status
    except BaseException as error:
        # Terminate only the group created for this invocation, including game children.
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=3)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        try:
            record("stop", error=repr(error), last_state=state)
        except OSError:
            pass
        print(f"R6 guard stopped: {error!r}", file=sys.stderr, flush=True)
        return 75
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("seconds", type=float)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.seconds <= 0 or args.seconds > 7200:
        parser.error("provide a command and a stage limit of 1–7200 seconds")
    with args.log.open("x", encoding="utf-8") as log:
        sys.exit(guard(log, args.command, args.seconds))
