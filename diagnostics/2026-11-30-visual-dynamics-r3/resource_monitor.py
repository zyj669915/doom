"""Windows resource monitor with immutable, crash-safe report snapshots."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback

from legacy_resources import MemoryMonitor, _now, probe_resources


class SnapshotMonitor(MemoryMonitor):
    """Keep the legacy resource measurements, thresholds, and stop latch."""

    def __init__(self, path, interval=2):
        super().__init__(path, interval)
        self.directory = self.path.with_suffix(".samples")
        self._seq = 0
        self._last_publication = None
        self._heartbeat_limit = max(10.0, 4 * self.interval)
        self._report.update(schema_version=2, publication="immutable_snapshot",
                            snapshot_directory=str(self.directory), failures=[])

    @property
    def stop_requested(self):
        with self._lock:
            if self._report["active"] and not self._shutdown.is_set():
                if self._thread is not None and not self._thread.is_alive():
                    self._request_stop("Resource monitor thread exited unexpectedly.")
                if (self._last_publication is not None
                        and time.monotonic() - self._last_publication > self._heartbeat_limit):
                    self._request_stop("Resource monitor publication heartbeat expired.")
            return self._report["stop_requested"]

    def _fault(self, field, reason, exc, temporary=None, destination=None, closed=None):
        item = {"type": type(exc).__name__, "message": str(exc),
                "winerror": getattr(exc, "winerror", None), "errno": getattr(exc, "errno", None),
                "temporary": temporary, "destination": str(destination) if destination else None,
                "temporary_handle_closed": closed, "event_utc": _now(),
                "traceback": traceback.format_exc()}
        with self._lock:
            item["last_published"] = self._report.get("last_published")
            item["sample_attempt"] = self._report["sample_count"]
            self._report[field].append(str(exc))
            self._report["failures"].append(item)
            self._request_stop(reason)
        print("RESOURCE MONITOR FAILURE", json.dumps(item, ensure_ascii=False), file=sys.stderr, flush=True)

    def _write_report(self):
        target = self.directory / f"{self._seq + 1:06d}.json"
        snapshot = self.report
        snapshot["sequence"] = self._seq + 1
        snapshot["snapshot_path"] = str(target)
        temporary, stream = None, None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.directory,
                                             prefix=f".{target.stem}.", suffix=".tmp", delete=False) as stream:
                temporary = stream.name
                json.dump(snapshot, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            # With a fresh destination, Windows readers of previous snapshots
            # never share a filename with this publication.
            os.rename(temporary, target)
        except Exception as exc:
            self._fault("write_errors", "Resource report publication failed.", exc,
                        temporary, target, None if stream is None else stream.closed)
            return False
        with self._lock:
            self._seq += 1
            self._last_publication = time.monotonic()
            self._report["last_published"] = {"sequence": self._seq, "path": str(target),
                                              "sample_count": snapshot["sample_count"],
                                              "sample_utc": snapshot.get("updated_at_utc")}
        return True

    def _sample_once(self):
        with self._lock:
            self._report["sample_count"] += 1
        try:
            sample = probe_resources()
            with self._lock:
                self._report["latest"] = sample
                self._update_measurements(sample)
        except Exception as exc:
            self._fault("sample_errors", "Resource sample failed or was invalid.", exc)
        with self._lock:
            self._report["updated_at_utc"] = _now()
        self._write_report()

    def _run(self):
        while not self._shutdown.wait(self.interval):
            self._sample_once()
            if self.stop_requested:
                return

    def _thread_entry(self):
        try:
            self._run()
            if not self._shutdown.is_set() and not self.stop_requested:
                raise RuntimeError("Resource monitor exited without a stop request.")
        except BaseException as exc:
            self._fault("sample_errors", "Resource monitor thread failed.", exc)
            if not self.report["write_errors"]:
                self._write_report()

    def __enter__(self):
        if self._entered:
            raise RuntimeError("Resource monitor can only be entered once.")
        self._entered = True
        with self._lock:
            self._report["active"] = True
            self._report["started_at_utc"] = _now()
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
            self._sample_once()
            if not self.stop_requested:
                self._thread = threading.Thread(target=self._thread_entry, name="Resource monitor", daemon=True)
                self._thread.start()
        except BaseException as exc:
            self._fault("write_errors" if not self.directory.is_dir() else "sample_errors",
                        "Resource monitor could not start.", exc, destination=self.directory)
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self._shutdown.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=self._heartbeat_limit)
        hung = self._thread is not None and self._thread.is_alive()
        with self._lock:
            self._report["active"] = False
            self._report["finished_at_utc"] = _now()
            if exc_value is not None:
                self._report["context_error"] = str(exc_value)
            if hung:
                self._request_stop("Resource monitor did not terminate.")
        if hung:
            print("RESOURCE MONITOR FAILURE: resource monitor did not terminate", file=sys.stderr, flush=True)
        elif not self.report["write_errors"]:
            if self.stop_requested:
                self._write_report()
            else:
                self._sample_once()
        return False
