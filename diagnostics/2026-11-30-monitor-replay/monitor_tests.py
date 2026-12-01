"""Exercise the monitor on this Windows host without starting a scientific job."""
from contextlib import contextmanager
import copy
from contextlib import nullcontext
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
import legacy_resources as legacy
import resource_monitor as current
from prepare_copies import write_json


def assert_until(predicate, timeout=3.0):
    start = time.monotonic()
    while not predicate():
        if time.monotonic() - start > timeout:
            raise AssertionError("timed out waiting for monitor state")
        time.sleep(.015)


@contextmanager
def open_without_delete_sharing(path, share):
    dll = c.WinDLL("kernel32", use_last_error=True)
    openw = dll.CreateFileW
    openw.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    openw.restype = w.HANDLE
    close = dll.CloseHandle
    close.argtypes = [w.HANDLE]
    close.restype = w.BOOL
    handle = openw(str(path), 0x80000000, share, None, 3, 0x80, None)
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        yield
    finally:
        if not close(handle):
            raise c.WinError(c.get_last_error())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_replace(root):
    rec = []
    for share in (1, 3, 7, None):
        dst = root / f"legacy-{share}.json"
        dst.write_text('{"sample":"good"}', encoding="utf-8")
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=root, delete=False,
                                         prefix=f"legacy-{share}-", suffix=".tmp") as f:
            src = Path(f.name)
            f.write('{"sample":"new"}')
            f.flush()
            os.fsync(f.fileno())
        closed = f.closed
        try:
            handle_context = open_without_delete_sharing(dst, share) if share is not None else nullcontext()
            with handle_context:
                os.replace(src, dst)
        except OSError as exc:
            rec.append({"share_mode": share, "winerror": exc.winerror, "errno": exc.errno,
                        "exception": type(exc).__name__, "source": str(src), "destination": str(dst),
                        "source_writer_closed": closed, "traceback": traceback.format_exc(),
                        "target_unchanged": json.loads(dst.read_text())["sample"] == "good"})
        else:
            rec.append({"share_mode": share, "winerror": None, "source_writer_closed": closed,
                        "replacement_succeeded": json.loads(dst.read_text())["sample"] == "new"})
    assert {row["winerror"] for row in rec[:2]} <= {5, 32}
    assert all(row["winerror"] is not None and row["target_unchanged"] for row in rec[:2])
    assert rec[3]["replacement_succeeded"]
    return rec


def normal(root):
    mon = current.SnapshotMonitor(root / "normal.json", interval=.07)
    with mon:
        initial = mon.directory / "000001.json"
        assert initial.is_file() and not mon.stop_requested
        h = sha(initial)
        with open_without_delete_sharing(initial, 3):
            # The historical fixed target and an immutable published snapshot
            # may both remain open while subsequent samples are published.
            assert_until(lambda: (mon.directory / "000004.json").is_file() or mon.stop_requested)
            assert not mon.stop_requested and sha(initial) == h
    snapshots = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(mon.directory.glob("*.json"))]
    assert len(snapshots) >= 5 and not mon.stop_requested
    assert snapshots[-1]["active"] is False and snapshots[-1]["finished_at_utc"]
    assert all(x["sequence"] == n and x["latest"]["ok"] for n, x in enumerate(snapshots, 1))
    return {"snapshots": len(snapshots), "reader_held_open_without_delete_share": True,
            "first_hash_unchanged": True, "final_active": snapshots[-1]["active"],
            "latest": snapshots[-1]["latest"]}


def blocked_publication(root):
    raw = root / "raw_before_stop.csv"
    raw.write_text("tick,value\n0,7\n", encoding="utf-8")
    before = sha(raw)
    mon = current.SnapshotMonitor(root / "blocked.json", interval=.25)
    with mon:
        previous = mon.directory / "000001.json"
        old = sha(previous)
        destination = mon.directory / "000002.json"
        destination.write_text('{"occupied":true}', encoding="utf-8")
        with open_without_delete_sharing(destination, 3):
            assert_until(lambda: mon.stop_requested)
            failure = mon.report["failures"][0]
            assert failure["winerror"] in (5, 32, 183) and failure["temporary_handle_closed"]
            assert failure["last_published"]["sequence"] == 1
            assert sha(previous) == old and sha(raw) == before
            assert Path(failure["temporary"]).exists()
    assert mon.stop_requested and not mon.report["active"]
    return {"failure": failure, "old_snapshot_retained": True, "raw_sha256": before,
            "raw_retained": True, "fault_temporary_retained": True}


@contextmanager
def substitute_probe(probe):
    old = current.probe_resources
    current.probe_resources = probe
    try:
        yield
    finally:
        current.probe_resources = old


def threshold(root, kind):
    sample = legacy.probe_resources()
    assert sample["ok"]
    counter = 0
    limit = legacy.SYSTEM_RESERVE_BYTES if kind == "ram" else legacy.ACTIVE_COMMIT_RESERVE_BYTES

    def simulated():
        nonlocal counter
        counter += 1
        data = copy.deepcopy(sample)
        if counter > 1:
            data[f"{kind}_available_bytes"] = limit - 1
        return data

    mon = current.SnapshotMonitor(root / f"below_{kind}.json", interval=.07)
    with substitute_probe(simulated), mon:
        assert not mon.stop_requested
        assert_until(lambda: mon.stop_requested)
    assert any(kind in reason for reason in mon.report["safety_stop_reasons"])
    return {"reserve_bytes": limit, "simulated_available_bytes": limit - 1,
            "safety_stop_reasons": mon.report["safety_stop_reasons"]}


def invalid_sample(root):
    sample = legacy.probe_resources()
    assert sample["ok"]
    calls = 0

    def missing():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("simulated resource API failure")
        return sample

    mon = current.SnapshotMonitor(root / "invalid_sample.json", interval=.07)
    with substitute_probe(missing), mon:
        assert_until(lambda: mon.stop_requested)
    assert mon.report["sample_errors"] and mon.report["failures"][0]["type"] == "OSError"
    return {"safety_stop_reasons": mon.report["safety_stop_reasons"], "failures": mon.report["failures"]}


def dead_thread(root):
    class Dies(current.SnapshotMonitor):
        def _run(self):
            raise SystemExit("simulated unexpected resource worker exit")

    mon = Dies(root / "thread_crash.json", interval=.07)
    with mon:
        assert_until(lambda: mon.stop_requested and mon.report["failures"])
    assert mon.report["failures"][0]["type"] == "SystemExit"
    assert json.loads(sorted(mon.directory.glob("*.json"))[-1].read_text(encoding="utf-8"))["stop_requested"]
    return {"safety_stop_reasons": mon.report["safety_stop_reasons"], "failures": mon.report["failures"]}


def main():
    root = RUN / "monitor_test_raw_v2"
    root.mkdir(exist_ok=False)
    tests = {"legacy_handle_reproducer": capture_replace, "normal_concurrent_reader": normal,
             "blocked_publication_and_retention": blocked_publication,
             "low_ram_stop": lambda p: threshold(p, "ram"),
             "low_commit_stop": lambda p: threshold(p, "commit"),
             "sample_error_stop": invalid_sample, "thread_exit_stop": dead_thread}
    result = {}
    for name, test in tests.items():
        try:
            result[name] = {"status": "VERIFIED", "observations": test(root)}
        except Exception:
            result[name] = {"status": "FAILED", "traceback": traceback.format_exc()}
        print(name, result[name]["status"], flush=True)
    passed = all(r["status"] == "VERIFIED" for r in result.values())
    write_json(RUN / "monitor_tests.json", {"status": "VERIFIED" if passed else "FAILED", "tests": result})
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())

