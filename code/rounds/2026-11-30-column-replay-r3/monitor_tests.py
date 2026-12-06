"""轻量级监视器行为与故障模式测试；只写测试沙箱，不触碰正式实验目录。"""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN))
import legacy_resources as lr  # noqa: E402

GENERIC_READ = 0x80000000
FILE_SHARE_READ = 0x00000001
OPEN_EXISTING = 3
FILE_ATTRIBUTE_NORMAL = 0x80
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                 wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
kernel32.CreateFileW.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL


def hold_without_delete_share(path: Path) -> int:
    """以不含 FILE_SHARE_DELETE 的共享模式打开目标文件，复现 Windows 拒绝替换。"""
    handle = kernel32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, None)
    if not handle or handle == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error(), "CreateFileW 失败")
    return handle


def release(handle: int) -> None:
    kernel32.CloseHandle(handle)


def case(name, purpose, fn):
    started = time.monotonic()
    try:
        detail = fn()
        passed = bool(detail.pop("pass"))
    except Exception as exc:
        passed, detail = False, {"error": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "purpose": purpose, "status": "PASS" if passed else "FAILED",
            "seconds": round(time.monotonic() - started, 2), "evidence": detail}


def t_normal(root):
    d = root / "normal"
    d.mkdir()
    target = d / "trace.json"
    with lr.MemoryMonitor(target, interval=0.5):
        time.sleep(1.2)
    report = json.loads(target.read_text(encoding="utf-8"))
    leftovers = sorted(p.name for p in d.glob(".*.tmp"))
    passed = (report["active"] is False and report["finished_at_utc"] and report["sample_count"] >= 3
              and report["started_at_utc"] and not report["write_errors"] and not report["stop_requested"]
              and not leftovers and report["write_publish_attempts"] == report["sample_count"])
    return {"pass": passed, "target_parses": True, "sample_count": report["sample_count"],
            "write_publish_attempts": report["write_publish_attempts"],
            "stop_requested": report["stop_requested"], "leftover_tmp": leftovers}


def t_transient(root):
    """目标文件被短暂独占：监视器应有限重试后自行恢复，且读者永不看到半截 JSON。"""
    d = root / "transient"
    d.mkdir()
    target = d / "trace.json"
    monitor = lr.MemoryMonitor(target, interval=2.0)
    monitor._sample_once()
    reader_errors = []
    stop_reader = threading.Event()

    def reader():
        while not stop_reader.is_set():
            try:
                json.loads(target.read_text(encoding="utf-8"))
            except Exception as exc:
                reader_errors.append(f"{type(exc).__name__}: {exc}")
            time.sleep(0.01)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    handle = hold_without_delete_share(target)
    timer = threading.Timer(0.30, release, [handle])
    timer.start()
    monitor._sample_once()
    timer.join()
    stop_reader.set()
    thread.join()
    report = monitor.report
    on_disk = json.loads(target.read_text(encoding="utf-8"))
    passed = (len(report["write_retry_events"]) >= 1 and not report["stop_requested"]
              and not report["write_errors"] and not reader_errors
              and on_disk["sample_count"] == report["sample_count"])
    return {"pass": passed, "retry_events": report["write_retry_events"],
            "stop_requested": report["stop_requested"], "write_errors": report["write_errors"],
            "reader_errors": reader_errors, "on_disk_sample_count": on_disk["sample_count"]}


def t_persistent(root):
    """目标文件被持续独占：重试耗尽后必须 fail-closed，且旧的完整报告不被破坏。"""
    d = root / "persistent"
    d.mkdir()
    target = d / "trace.json"
    monitor = lr.MemoryMonitor(target, interval=2.0)
    monitor._sample_once()
    baseline = json.loads(target.read_text(encoding="utf-8"))
    handle = hold_without_delete_share(target)
    waited = None
    try:
        started = time.monotonic()
        monitor._sample_once()
        waited = round(time.monotonic() - started, 2)
    finally:
        release(handle)
    report = monitor.report
    fatal = sorted(p.name for p in d.glob("trace.json.fatal-*.json"))
    on_disk = json.loads(target.read_text(encoding="utf-8"))
    leftovers = sorted(p.name for p in d.glob(".*.tmp"))
    passed = (report["stop_requested"] and "REPORT_WRITE" in report["stop_codes"] and report["write_errors"]
              and fatal and on_disk["sample_count"] == baseline["sample_count"] and not leftovers)
    return {"pass": passed, "stop_requested": report["stop_requested"], "stop_codes": report["stop_codes"],
            "write_errors": report["write_errors"], "fatal_notes": fatal,
            "on_disk_intact": on_disk["sample_count"] == baseline["sample_count"],
            "blocked_seconds": waited, "leftover_tmp": leftovers}


def t_reserve(root):
    """模拟系统可用内存低于安全余量：必须请求安全停止，且阈值未被改动。"""
    d = root / "reserve"
    d.mkdir()
    saved = (lr.SYSTEM_RESERVE_BYTES, lr.ACTIVE_COMMIT_RESERVE_BYTES)
    lr.SYSTEM_RESERVE_BYTES = 10 ** 15
    lr.ACTIVE_COMMIT_RESERVE_BYTES = 10 ** 15
    try:
        monitor = lr.MemoryMonitor(d / "trace.json", interval=1.0)
        monitor._sample_once()
        report = monitor.report
    finally:
        lr.SYSTEM_RESERVE_BYTES, lr.ACTIVE_COMMIT_RESERVE_BYTES = saved
    restored = (lr.SYSTEM_RESERVE_BYTES, lr.ACTIVE_COMMIT_RESERVE_BYTES) == saved
    passed = (report["stop_requested"] and {"RESERVE_RAM", "RESERVE_COMMIT"} <= set(report["stop_codes"])
              and restored and report["min_ram_available_bytes"] is not None)
    return {"pass": passed, "stop_codes": report["stop_codes"],
            "safe_stop_reasons": report["safety_stop_reasons"], "thresholds_restored": restored}


def t_sample_failure(root):
    """采样函数异常：必须判为未知并安全停止，而不是把未知当成零用量。"""
    d = root / "sample-failure"
    d.mkdir()
    original = lr.probe_resources

    def boom():
        raise OSError("simulated probe failure")

    lr.probe_resources = boom
    try:
        monitor = lr.MemoryMonitor(d / "trace.json", interval=1.0)
        monitor._sample_once()
        report = monitor.report
    finally:
        lr.probe_resources = original
    passed = (report["stop_requested"] and "SAMPLE_UNKNOWN" in report["stop_codes"]
              and bool(report["sample_errors"]) and report["latest"] is None)
    return {"pass": passed, "stop_codes": report["stop_codes"],
            "sample_errors": report["sample_errors"]}


def t_thread_death(root):
    """采样线程异常终止：必须置停止标志，guard 侧线程存活检查也必须失败。"""
    d = root / "thread-death"
    d.mkdir()
    monitor = lr.MemoryMonitor(d / "trace.json", interval=0.2)
    original = monitor._sample_once
    calls = {"n": 0}

    def unstable():
        calls["n"] += 1
        if calls["n"] >= 2:
            raise RuntimeError("simulated sampling thread crash")
        original()

    monitor._sample_once = unstable
    monitor.__enter__()
    deadline = time.monotonic() + 5
    while monitor.thread_alive and time.monotonic() < deadline:
        time.sleep(0.05)
    alive = monitor.thread_alive
    report = monitor.report
    monitor._sample_once = original
    monitor.__exit__(None, None, None)
    on_disk = json.loads((d / "trace.json").read_text(encoding="utf-8"))
    passed = (not alive and report["stop_requested"] and "MONITOR_THREAD" in report["stop_codes"]
              and on_disk["active"] is False and on_disk["stop_requested"])
    return {"pass": passed, "thread_alive_after_crash": alive, "stop_codes": report["stop_codes"],
            "sample_errors": report["sample_errors"]}


def t_crash_preserves(root):
    """进程被强制中断（不走 __exit__）：已写报告与原始数据必须保留，且不留临时文件。"""
    d = root / "crash"
    d.mkdir()
    code = (
        "import os, sys, time\n"
        f"sys.path.insert(0, r'{RUN}')\n"
        "import legacy_resources as lr\n"
        f"mon = lr.MemoryMonitor(r'{d / 'trace.json'}', interval=0.4)\n"
        "mon.__enter__()\n"
        "time.sleep(1.0)\n"
        f"open(r'{d / 'raw.bin'}', 'wb').write(b'replay-window-data')\n"
        "os._exit(7)\n"
    )
    completed = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", code],
                               capture_output=True, text=True)
    report = json.loads((d / "trace.json").read_text(encoding="utf-8"))
    raw = d / "raw.bin"
    leftovers = sorted(p.name for p in d.glob(".*.tmp"))
    passed = (completed.returncode == 7 and raw.is_file() and raw.stat().st_size == 18
              and not leftovers and report["sample_count"] >= 1 and report["finished_at_utc"] is None)
    return {"pass": passed, "child_returncode": completed.returncode,
            "report_active_without_finish": report["finished_at_utc"] is None,
            "raw_data_preserved": raw.is_file(), "leftover_tmp": leftovers,
            "child_stderr": completed.stderr.strip()[-300:]}


def main():
    root = RUN / "monitor_tests_sandbox"
    if root.exists():
        raise SystemExit(f"测试沙箱已存在，拒绝覆盖：{root}")
    root.mkdir()
    cases = [
        ("normal_write", "正常资源采样与原子报告写入", t_normal),
        ("transient_lock_recovered", "目标文件被短暂占用时有限重试后恢复", t_transient),
        ("persistent_lock_fail_closed", "目标文件持续占用时重试耗尽并安全停止", t_persistent),
        ("reserve_threshold_stop", "可用内存低于安全余量时安全停止", t_reserve),
        ("sample_failure_stop", "资源采样失败判为未知并安全停止", t_sample_failure),
        ("monitor_thread_death", "采样线程异常终止时置停止标志", t_thread_death),
        ("crash_preserves_records", "进程强制中断后报告与原始数据保留", t_crash_preserves),
    ]
    results = [case(name, purpose, (lambda fn=fn: fn(root))) for name, purpose, fn in cases]
    summary = {
        "schema_version": 1,
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "monitor_module_sha256": __import__("hashlib").sha256(
            (RUN / "legacy_resources.py").read_bytes()).hexdigest(),
        "guard_module_sha256": __import__("hashlib").sha256((RUN / "guard.py").read_bytes()).hexdigest(),
        "all_passed": all(item["status"] == "PASS" for item in results),
        "thresholds_unchanged": [lr.SYSTEM_RESERVE_BYTES, lr.ACTIVE_COMMIT_RESERVE_BYTES],
        "cases": results,
    }
    (RUN / "monitor_tests.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for item in results:
        print(f"{item['status']:6} {item['name']:28} {item['seconds']:>5}s")
        if item["status"] != "PASS":
            print("       ", json.dumps(item["evidence"], ensure_ascii=False)[:600])
    print("ALL PASSED" if summary["all_passed"] else "SOME CASES FAILED")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
