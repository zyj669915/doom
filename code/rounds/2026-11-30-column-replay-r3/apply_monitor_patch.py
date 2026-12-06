"""Apply the isolated monitor patch and emit monitor.patch; never touches the sealed run."""
import difflib
import hashlib
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent
FILES = ("legacy_resources.py", "guard.py")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sub1(text, old, new):
    assert text.count(old) == 1, f"expected exactly one match: {old[:60]!r}"
    return text.replace(old, new)


def subn(text, old, new, count):
    assert text.count(old) == count, f"expected {count} matches: {old[:60]!r}"
    return text.replace(old, new)


RES_NEW = '''    def _retry_delays(self) -> tuple[float, ...]:
        """把重试总等待限制在采样间隔内，避免阻塞采样线程造成漏采样。"""
        budget = max(0.05, min(0.6 * self.interval, 1.5))
        delays: list[float] = []
        used = 0.0
        for delay in WRITE_RETRY_BACKOFF_SECONDS:
            if used + delay > budget:
                break
            delays.append(delay)
            used += delay
        return tuple(delays)

    def _write_fatal_note(self, message: str) -> None:
        """重试耗尽后只写一次的故障记录；绝不覆盖正式报告。"""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        note = self.path.with_name(f"{self.path.name}.fatal-{stamp}.json")
        try:
            with note.open("x", encoding="utf-8") as stream:
                json.dump({"pid": os.getpid(), "report_path": str(self.path), "message": message,
                           "report": self._report}, stream, ensure_ascii=False, indent=2,
                          allow_nan=False)
                stream.write("\\n")
        except Exception:
            pass

    def _write_report(self) -> None:
        """原子发布资源报告：仅对共享/占用类错误有限重试，耗尽后仍然 fail-closed。"""
        delays = self._retry_delays()
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(len(delays) + 1):
            attempts += 1
            self._report["write_publish_attempts"] += 1
            temporary: str | None = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                descriptor, temporary = tempfile.mkstemp(
                    prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
                )
                stream = None
                try:
                    stream = os.fdopen(descriptor, "w", encoding="utf-8")
                    json.dump(self._report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                finally:
                    if stream is not None:
                        stream.close()
                    else:
                        try:
                            os.close(descriptor)
                        except OSError:
                            pass
                os.replace(temporary, self.path)
                temporary = None
                if attempts > 1:
                    self._report["write_retry_events"].append({
                        "attempts": attempts,
                        "wait_seconds": round(sum(delays[:attempts - 1]), 3),
                        "recovered_at_utc": _now(),
                        "error": f"{type(last_error).__name__}: {last_error}",
                    })
                return
            except Exception as exc:
                last_error = exc
                retryable = isinstance(exc, OSError) and getattr(exc, "winerror", None) in RETRYABLE_WINERRORS
                if not retryable or attempt >= len(delays):
                    break
                time.sleep(delays[attempt])
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
        message = f"资源报告原子写入失败（共尝试 {attempts} 次）：{last_error}"
        if message not in self._report["write_errors"]:
            self._report["write_errors"].append(message)
        self._write_fatal_note(message)
        self._request_stop("无法可靠写入资源报告，按保守原则请求安全停止。", "REPORT_WRITE")

'''


def patch_resources(text):
    text = sub1(text, "import sys\nimport tempfile\nimport threading\n",
                "import sys\nimport tempfile\nimport threading\nimport time\n")
    text = sub1(text,
                "SYSTEM_RESERVE_BYTES = 3 * GIB\nACTIVE_COMMIT_RESERVE_BYTES = 512 * MIB\n",
                "SYSTEM_RESERVE_BYTES = 3 * GIB\nACTIVE_COMMIT_RESERVE_BYTES = 512 * MIB\n"
                "# Windows 在目标文件被短暂占用时对原子替换返回 WinError 5/32/33。\n"
                "RETRYABLE_WINERRORS = frozenset({5, 32, 33})\n"
                "WRITE_RETRY_BACKOFF_SECONDS = (0.05, 0.1, 0.2, 0.4)\n")
    text = sub1(text,
                '            "sample_errors": [],\n            "write_errors": [],\n',
                '            "sample_errors": [],\n            "write_errors": [],\n'
                '            "write_retry_events": [],\n'
                '            "write_publish_attempts": 0,\n'
                '            "stop_codes": [],\n')
    text = sub1(text,
                "    def _request_stop(self, reason: str) -> None:\n"
                '        self._report["stop_requested"] = True\n'
                '        if reason not in self._report["safety_stop_reasons"]:\n'
                '            self._report["safety_stop_reasons"].append(reason)\n',
                "    def _request_stop(self, reason: str, code: str = \"UNSPECIFIED\") -> None:\n"
                '        self._report["stop_requested"] = True\n'
                '        if reason not in self._report["safety_stop_reasons"]:\n'
                '            self._report["safety_stop_reasons"].append(reason)\n'
                '        if code not in self._report["stop_codes"]:\n'
                '            self._report["stop_codes"].append(code)\n')
    text = subn(text,
                'self._request_stop("资源采样失败或未知，按保守原则请求安全停止。")',
                'self._request_stop("资源采样失败或未知，按保守原则请求安全停止。", "SAMPLE_UNKNOWN")',
                2)
    text = sub1(text,
                "                self._request_stop(\n"
                '                    f"系统 {name} 可用量低于安全余量 {reserve} 字节，请在转移边界保存并退出。"\n'
                "                )\n",
                "                self._request_stop(\n"
                '                    f"系统 {name} 可用量低于安全余量 {reserve} 字节，请在转移边界保存并退出。",\n'
                '                    f"RESERVE_{name.upper()}",\n'
                "                )\n")
    text = sub1(text,
                '                self._request_stop("资源监视线程不可用，请求安全停止。")',
                '                self._request_stop("资源监视线程不可用，请求安全停止。", "MONITOR_THREAD")')

    start = text.index("    def _write_report(self) -> None:\n")
    end = text.index("    def _sample_once(self) -> None:\n")
    text = text[:start] + RES_NEW + text[end:]

    text = sub1(text,
                '        with self._lock:\n            return copy.deepcopy(self._report)\n',
                '        with self._lock:\n            return copy.deepcopy(self._report)\n\n'
                '    @property\n'
                '    def thread_alive(self) -> bool:\n'
                '        """采样线程是否仍在运行；线程已死等于监视器无法履职。"""\n'
                '        return self._thread is not None and self._thread.is_alive()\n')
    text = sub1(text,
                "    def _run(self) -> None:\n"
                "        while not self._shutdown.wait(self.interval):\n"
                "            self._sample_once()\n",
                "    def _run(self) -> None:\n"
                "        try:\n"
                "            while not self._shutdown.wait(self.interval):\n"
                "                self._sample_once()\n"
                "        except BaseException as exc:\n"
                "            with self._lock:\n"
                '                self._report["sample_errors"].append(f"资源监视线程异常终止：{exc!r}")\n'
                '                self._request_stop("资源监视线程异常终止，请求安全停止。", "MONITOR_THREAD")\n'
                "                self._write_report()\n"
                "        finally:\n"
                '            self._report["thread_stopped_at_utc"] = _now()\n')
    return text


def patch_guard(text):
    text = sub1(text,
                '    def check():\n'
                '        report = monitor.report\n'
                '        if monitor.stop_requested:\n'
                '            raise RuntimeError("resource monitor requested stop")\n',
                '    def check():\n'
                '        report = monitor.report\n'
                '        if monitor.stop_requested:\n'
                '            codes = ",".join(report.get("stop_codes") or []) or "UNSPECIFIED"\n'
                '            raise RuntimeError(f"resource monitor requested stop: code={codes}")\n'
                '        if not monitor.thread_alive:\n'
                '            raise RuntimeError("resource monitor sampling thread is not alive")\n')
    text = sub1(text,
                '        ans = module.run(out, check)\n        check()\n    return ans\n',
                '        ans = module.run(out, check)\n        check()\n'
                '    final = monitor.report\n'
                '    print(f"monitor summary: samples={final[\'sample_count\']} "\n'
                '          f"write_attempts={final[\'write_publish_attempts\']} "\n'
                '          f"recovered_retries={len(final[\'write_retry_events\'])} "\n'
                '          f"write_failures={len(final[\'write_errors\'])} "\n'
                '          f"stop={final[\'stop_requested\']} codes={final[\'stop_codes\']}", flush=True)\n'
                '    return ans\n')
    return text


def main():
    record = {"originals_sha256": {}, "patched_sha256": {}, "patch": "monitor.patch"}
    diffs = []
    patcher = {"legacy_resources.py": patch_resources, "guard.py": patch_guard}
    for name in FILES:
        source = (RUN / name).read_text(encoding="utf-8")
        record["originals_sha256"][name] = digest(source)
        patched = patcher[name](source)
        record["patched_sha256"][name] = digest(patched)
        diffs.append("".join(difflib.unified_diff(source.splitlines(keepends=True),
                                                  patched.splitlines(keepends=True),
                                                  f"a/{name}", f"b/{name}")))
        (RUN / name).write_text(patched, encoding="utf-8", newline="\n")
    (RUN / "monitor.patch").write_text("".join(diffs), encoding="utf-8", newline="\n")
    (RUN / "apply_monitor_patch.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("patched:", ", ".join(FILES))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
